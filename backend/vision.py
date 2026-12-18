"""Optional, manually enabled image input for llama.cpp OpenAI-compatible VLMs.
Only real raster images are accepted. No images are ever sent unless opt-in is true.
"""
from __future__ import annotations
import base64
import io
import mimetypes
from pathlib import Path
from . import workspace

IMAGE_EXTENSIONS={'.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.webp':'image/webp','.gif':'image/gif'}
MAX_IMAGE_BYTES=8 * 1024 * 1024
MAX_IMAGES_PER_TURN=4
MAX_IMAGE_SIDE=1600

def is_image(path:str)->bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS

def _verified_kind(data:bytes)->str|None:
    if data.startswith(b'\x89PNG\r\n\x1a\n'): return 'image/png'
    if data.startswith(b'\xff\xd8\xff'):return 'image/jpeg'
    if data.startswith(b'RIFF') and data[8:12]==b'WEBP':return 'image/webp'
    if data.startswith((b'GIF87a',b'GIF89a')):return 'image/gif'
    return None

def image_parts(cid:str,paths:list[str])->list[dict]:
    paths=[p for p in paths if is_image(p)]
    if len(paths)>MAX_IMAGES_PER_TURN:
        raise ValueError(f'حداکثر {MAX_IMAGES_PER_TURN} تصویر در هر نوبت مجاز است.')
    output=[]
    for rel in paths:
        path=workspace.secure(cid,rel)
        if not path.is_file():raise ValueError('تصویر وجود ندارد')
        if path.stat().st_size>workspace.MAX_UPLOAD:raise ValueError('حجم تصویر نامعتبر است')
        raw=path.read_bytes()
        mime=_verified_kind(raw)
        if not mime:raise ValueError('فایل پیوست، تصویر معتبر JPEG/PNG/WebP/GIF نیست: '+path.name)
        # Pillow is optional: use it to reduce huge frames/animations to a single RGB/JPEG.
        try:
            from PIL import Image,ImageOps
            with Image.open(io.BytesIO(raw)) as im:
                im.seek(0)
                im=ImageOps.exif_transpose(im)
                if im.width*im.height>24_000_000:
                    raise ValueError('ابعاد تصویر بیش از حد مجاز است (حداکثر ۲۴ مگاپیکسل).')
                if max(im.size)>MAX_IMAGE_SIDE or len(raw)>MAX_IMAGE_BYTES or mime=='image/gif':
                    im.thumbnail((MAX_IMAGE_SIDE,MAX_IMAGE_SIDE))
                    frame=im.convert('RGB');out=io.BytesIO();frame.save(out,'JPEG',quality=84,optimize=True)
                    raw=out.getvalue();mime='image/jpeg'
        except ImportError:
            if len(raw)>MAX_IMAGE_BYTES:raise ValueError('برای پردازش تصویر بزرگ، Pillow را نصب کنید یا فایل را کوچک‌تر بفرستید.')
        except (OSError,ValueError) as exc:
            raise ValueError('تصویر نامعتبر یا بیش از حد بزرگ است: '+str(exc)) from exc
        if len(raw)>MAX_IMAGE_BYTES:raise ValueError('تصویر بیش از ۸ مگابایت است.')
        encoded=base64.b64encode(raw).decode('ascii')
        output.append({'type':'image_url','image_url':{'url':f'data:{mime};base64,{encoded}'}})
    return output

def multimodal_content(cid:str,text:str,paths:list[str])->list[dict]:
    if not any(is_image(p) for p in paths):return [{'type':'text','text':text}]
    names=[Path(p).name for p in paths if is_image(p)]
    return [{'type':'text','text':text+'\n[Attached image files: '+', '.join(names)+']'}]+image_parts(cid,paths)
