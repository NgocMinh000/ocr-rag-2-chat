import pathlib, sys, urllib.request, io
from PIL import Image, ImageOps
R = pathlib.Path(sys.argv[1]); out = R / "photos"
for name in (R / "photos.txt").read_text().split():
    target = out / (name.rsplit(".", 1)[0] + ".jpg")
    if target.exists():
        continue
    data = urllib.request.urlopen(f"https://huggingface.co/datasets/Delores-Lin/MDPBench/resolve/main/MDPBench_img_public/{name}", timeout=120).read()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")  # upright as the engine sees it
    im.thumbnail((1600, 1600)); im.save(target, quality=92)
print(len(list(out.iterdir())))
