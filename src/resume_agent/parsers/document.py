import re, unicodedata
from pathlib import Path
from typing import Protocol
import fitz
from docx import Document
from resume_agent.config import settings
from resume_agent.errors import PipelineError
from resume_agent.schemas import RawBlock, RawDoc

class OCRBackend(Protocol):
    async def extract(self, path: Path) -> RawDoc: ...

def _normalize(text: str) -> str:
    text=unicodedata.normalize("NFKC",text).replace("\r","")
    text=re.sub(r"(?<=\w)-\n(?=\w)","",text)
    text=re.sub(r"(?<!\n)\n(?!\n)"," ",text)
    return re.sub(r"[ \t]+"," ",text).strip()

def _assemble(resume_id: str, fmt: str, page_count: int, raw_blocks: list[tuple[int|None,str,list[float]|None,str]]) -> RawDoc:
    blocks: list[RawBlock] = []; parts: list[str] = []; offset=0
    for idx,(page,kind,bbox,text) in enumerate(raw_blocks):
        value=_normalize(text)
        if not value: continue
        if parts: offset+=2
        start=offset; parts.append(value); offset+=len(value)
        blocks.append(RawBlock(block_id=f"b{idx}",page=page,kind=kind,text=value,char_start=start,char_end=offset,bbox=bbox))
    full="\n\n".join(parts); ratio=min(1.0,len(full)/max(page_count*200,1))
    if len(full)<20 or ratio<0.05:
        raise PipelineError("EMPTY_TEXT_LAYER","parse","未检测到可解析文本，可能是扫描件；请上传可搜索 PDF 或 DOCX")
    return RawDoc(resume_id=resume_id,source_format=fmt,page_count=page_count,char_count=len(full),text_layer_ratio=ratio,full_text=full,blocks=blocks,warnings=[])

def _pdf(path: Path,resume_id: str) -> RawDoc:
    try: doc=fitz.open(path)
    except Exception as exc: raise PipelineError("INVALID_PDF","parse","PDF 文件损坏或无法读取") from exc
    if len(doc)>settings().max_resume_pages: raise PipelineError("TOO_MANY_PAGES","parse",f"PDF 超过 {settings().max_resume_pages} 页限制")
    items: list[tuple[int | None, str, list[float] | None, str]] = []
    for page_no,page in enumerate(doc,1):
        page_width=page.rect.width; page_blocks: list[tuple[float, float, float, float, str]] = []
        for block in page.get_text("blocks"):
            x0,y0,x1,y1,text,*_=block
            if text.strip(): page_blocks.append((x0,y0,x1,y1,text))
        left=[x[0] for x in page_blocks if x[0]<page_width*.45]; right=[x[0] for x in page_blocks if x[0]>page_width*.55]
        two_col=bool(left and right and min(right)-max(left)>page_width*.15)
        if two_col:
            page_blocks.sort(key=lambda x: (0 if x[0] < page_width / 2 else 1, x[1], x[0]))
        else:
            page_blocks.sort(key=lambda x: (x[1], x[0]))
        items.extend((page_no,"paragraph",[x0,y0,x1,y1],text) for x0,y0,x1,y1,text in page_blocks)
    return _assemble(resume_id,"pdf",len(doc),items)

def _docx(path: Path,resume_id: str) -> RawDoc:
    try: doc=Document(str(path))
    except Exception as exc: raise PipelineError("INVALID_DOCX","parse","Word 文件无法解析，请另存为 .docx 或 PDF") from exc
    items: list[tuple[int | None, str, list[float] | None, str]] = [
        (None, "paragraph", None, p.text) for p in doc.paragraphs if p.text.strip()
    ]
    for table in doc.tables:
        text="\n".join(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
        items.append((None,"table",None,text))
    return _assemble(resume_id,"docx",1,items)

def parse_document(path: Path,resume_id: str) -> RawDoc:
    suffix=path.suffix.lower(); head=path.read_bytes()[:8]
    if suffix==".pdf" and head.startswith(b"%PDF"): return _pdf(path,resume_id)
    if suffix==".docx" and head.startswith(b"PK"): return _docx(path,resume_id)
    raise PipelineError("UNSUPPORTED_FORMAT","parse","仅支持带文本层的 PDF 与 .docx 文件")
