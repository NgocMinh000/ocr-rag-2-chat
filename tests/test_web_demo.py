import json
import zipfile

import pytest
from PIL import Image

from web_demo.crop_recorder import CropRecorder
from web_demo.preview_runner import docx_text, preview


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
