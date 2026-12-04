import asyncio
import json
import time
import zipfile
from pathlib import Path

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from web_demo import app as module
from web_demo.engine_runner import CropRecorder
from web_demo.preview_runner import docx_text, preview


def fake_engine(monkeypatch):
    class Process:
        returncode = 0

        async def communicate(self):
            return b'{"status":"ready","gpu":"test GPU"}', b''

        async def wait(self):
            return 0

    async def spawn(*args, **kwargs):
        if "run" in args:
            output = Path(args[args.index("--output") + 1])
            output.mkdir()
            (output / "document.md").write_text("Tiếng Việt", encoding="utf-8")
            (output / "manifest.json").write_text(json.dumps({"artifacts": {"document.md": {}}, "processor": "mineru_pipeline"}))
        elif any(str(arg).endswith("preview_runner.py") for arg in args):
            target = Path(args[3])
            target.write_text(json.dumps({"kind": "pdf", "pages": 2}))
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)


def test_upload_validation_and_origin(tmp_path, monkeypatch):
    fake_engine(monkeypatch)
    monkeypatch.setattr(module, "MAX_BYTES", 16)
    with TestClient(module.create_app(tmp_path / "bundle", tmp_path / "data")) as client:
        assert client.post('/api/jobs?filename=x.exe', content=b'abc').status_code == 415
        assert client.post('/api/jobs?filename=x.pdf', content=b'bad').status_code == 415
        assert client.post('/api/jobs?filename=x.pdf', content=b'').status_code == 400
        assert client.post('/api/jobs?filename=x.pdf', content=b'%PDF-' + b'x'*20).status_code == 413
        assert client.post('/api/jobs?filename=../x.pdf', content=b'%PDF-test').status_code == 400
        assert client.post('/api/jobs?filename=x.pdf', content=b'%PDF-test', headers={'Origin':'https://evil.example'}).status_code == 403
        assert client.get('/api/jobs').json() == []


def test_document_completion_and_artifact_boundary(tmp_path, monkeypatch):
    fake_engine(monkeypatch)
    with TestClient(module.create_app(tmp_path / "bundle", tmp_path / "data")) as client:
        response = client.post('/api/jobs?filename=test.pdf&parse_method=ocr', content=b'%PDF-test')
        assert response.status_code == 202
        job_id = response.json()['id']
        for _ in range(100):
            job = client.get(f'/api/jobs/{job_id}').json()
            if job['status'] == 'completed':
                break
            time.sleep(.01)
        assert job['status'] == 'completed'
        assert job['parse_method'] == 'ocr'
        assert client.get(f'/api/jobs/{job_id}/artifacts/document.md').text == 'Tiếng Việt'
        assert client.get(f'/api/jobs/{job_id}/artifacts/engine.log').status_code == 404
        assert client.get('/api/jobs/not-a-uuid').status_code == 404
        assert client.get(f'/api/jobs/{job_id}/source').content == b'%PDF-test'
        assert client.get(f'/api/jobs/{job_id}/preview').json()['pages'] == 2
        assert client.get(f'/api/jobs/{job_id}/pages/3').status_code == 404
        assert client.get(f'/api/jobs/{job_id}/pages/0').status_code == 404
        assert client.get(f'/api/jobs/{job_id}/pages/1?mode=../../source').status_code == 422
        assert client.get(f'/api/jobs/{job_id}/pages/1?mode=layout').status_code == 404
        assert client.get(f'/api/jobs/{job_id}/visualizations/source').status_code == 404
        assert client.get(f'/api/jobs/{job_id}/inspection').json()['available'] is False
        assert client.get(f'/api/jobs/{job_id}/inspection?offset=-1').status_code == 422
        assert client.get(f'/api/jobs/{job_id}/inspection?limit=101').status_code == 422
        recorder = CropRecorder(tmp_path / 'data' / job_id / 'inspection')
        recorder.begin([Image.new('RGB', (80, 20), 'white')], lambda image: image)
        inspected = client.get(f'/api/jobs/{job_id}/inspection').json()
        assert inspected['captured'] == 1
        assert inspected['provenance'] == 'vietocr_recognizer_input'
        assert client.get(f'/api/jobs/{job_id}/crops/crop-000001.png').headers['content-type'] == 'image/png'
        assert client.get(f'/api/jobs/{job_id}/crops/index.json').status_code == 404
        path = recorder.directory / 'crop-000001.png'
        path.unlink()
        path.symlink_to(tmp_path / 'data' / job_id / 'source.pdf')
        assert client.get(f'/api/jobs/{job_id}/crops/crop-000001.png').status_code == 404
        viewer = client.get('/docx-viewer.html')
        policy = viewer.headers['content-security-policy']
        assert "sandbox allow-scripts" in policy and "connect-src 'none'" in policy
        assert 'allow-same-origin' not in policy


def test_restart_preserves_results_and_marks_interrupted(tmp_path, monkeypatch):
    fake_engine(monkeypatch)
    job_id = 'a' * 32
    directory = tmp_path / 'data' / job_id
    directory.mkdir(parents=True)
    (directory / 'status.json').write_text(json.dumps(dict(id=job_id, status='processing', created_at=1)))
    with TestClient(module.create_app(tmp_path / 'bundle', tmp_path / 'data')) as client:
        job = client.get(f'/api/jobs/{job_id}').json()
        assert job['status'] == 'failed'
        assert 'gián đoạn' in job['error']


def test_capture_preserves_recognizer_and_bounds(tmp_path):
    returned = ([("Tiếng Việt có dấu", 0.99), ("Hà Nội", 0.98)], 1.25)
    inputs = [Image.new('RGB', (32, 10), (20, 40, 60))] * 2
    class Recognizer:
        def __call__(self, images, **kwargs):
            assert images is inputs
            assert kwargs == {'tqdm_enable': True}
            return returned
    recorder = CropRecorder(tmp_path / 'inspection')
    recorder.MAX_CROPS = 1
    recorder.install(Recognizer, lambda image: image)
    assert Recognizer()(inputs, tqdm_enable=True) is returned
    index = json.loads((recorder.directory / 'index.json').read_text())
    assert (index['total'], index['captured'], index['truncated']) == (2, 1, True)
    assert index['crops'][0]['text'] == 'Tiếng Việt có dấu'
    with Image.open(recorder.directory / index['crops'][0]['filename']) as crop:
        assert crop.size == (32, 10)
        assert crop.getpixel((0, 0)) == (20, 40, 60)


def test_capture_failure_does_not_change_inference(tmp_path, monkeypatch):
    class Recognizer:
        def __call__(self, images):
            return [('tiếng Việt', .9)], .1
    recorder = CropRecorder(tmp_path / 'inspection')
    recorder.install(Recognizer, lambda image: image)
    monkeypatch.setattr(recorder, 'begin', lambda *args: (_ for _ in ()).throw(OSError('full')))
    assert Recognizer()([1])[0] == [('tiếng Việt', .9)]
    assert 'OSError' in recorder.error


def test_docx_preview_reads_source_and_rejects_entities(tmp_path):
    source = tmp_path / 'source.docx'
    def write_xml(xml):
        with zipfile.ZipFile(source, 'w') as archive:
            archive.writestr('word/document.xml', xml)
    write_xml('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Tiếng Việt &lt;script&gt;</w:t></w:r></w:p></w:body></w:document>')
    assert docx_text(source)['text'] == 'Tiếng Việt <script>'
    write_xml('<!DOCTYPE x [<!ENTITY e "bad">]><x/>')
    with pytest.raises(ValueError):
        docx_text(source)


def test_pdf_preview_all_pages_and_portable_renderer(tmp_path, monkeypatch):
    from pypdf import PdfWriter
    from web_demo import preview_runner
    source = tmp_path / 'source.pdf'
    writer = PdfWriter()
    writer.add_blank_page(300, 500)
    writer.add_blank_page(500, 300)
    writer.write(source)
    output = tmp_path / 'preview.json'
    preview(source, output, None)
    assert json.loads(output.read_text()) == {'kind': 'pdf', 'pages': 2, 'sizes': [[300, 500], [500, 300]]}
    monkeypatch.setattr(preview_runner.shutil, 'which', lambda name: None)
    image = tmp_path / 'page.png'
    preview(source, image, 2)
    with Image.open(image) as png:
        assert png.size == (1600, 960)
    with pytest.raises(ValueError):
        preview(source, image, 3)


def test_image_preview_is_single_upright_page(tmp_path):
    source = tmp_path / 'source.jpg'
    exif = Image.Exif()
    exif[274] = 6  # rotate 90° CW when displayed, as phones store portrait photos
    Image.new('RGB', (400, 200), 'white').save(source, exif=exif)
    info = tmp_path / 'preview.json'
    preview(source, info, None)
    assert json.loads(info.read_text()) == {'kind': 'pdf', 'source': 'image', 'pages': 1, 'sizes': [[200, 400]]}
    page = tmp_path / 'page.png'
    preview(source, page, 1)
    with Image.open(page) as png:
        assert png.format == 'PNG' and png.size == (200, 400)
    big = tmp_path / 'big.png'
    Image.new('RGB', (3200, 1000), 'white').save(big)
    preview(big, page, 1)
    with Image.open(page) as png:
        assert png.size == (1600, 500)
    with pytest.raises(ValueError):
        preview(source, page, 2)



def test_preview_rotates_like_the_engine(tmp_path):
    source = tmp_path / 'source.png'
    image = Image.new('RGB', (400, 200), 'white')
    image.putpixel((0, 0), (255, 0, 0))
    image.save(source)
    page = tmp_path / 'page.png'
    preview(source, page, 1, rotate=180)
    with Image.open(page) as png:
        assert png.size == (400, 200) and png.getpixel((399, 199))[:3] == (255, 0, 0)
    preview(source, page, 1, rotate=90)  # counter-clockwise: top-left goes to bottom-left
    with Image.open(page) as png:
        assert png.size == (200, 400) and png.getpixel((0, 399))[:3] == (255, 0, 0)
    with pytest.raises(ValueError):
        preview(source, tmp_path / 'info.json', None, rotate=90)
