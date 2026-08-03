import hashlib, re
import numpy as np
from rank_bm25 import BM25Okapi
from resume_agent.config import settings
from resume_agent.schemas import Chunk, Evidence, JDProfile, RawDoc
from resume_agent.storage.repository import repo

SECTION_PATTERNS={"experience":r"工作|职业|employment|work experience","project":r"项目|projects?","education":r"教育|education","skill":r"技能|技术栈|skills?|technical"}
def _tokens(text:str)->list[str]: return re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]*|[\u4e00-\u9fff]",text.lower())
def local_embedding(text:str,dim:int|None=None)->list[float]:
    dim=dim or settings().embedding_dim; vec=np.zeros(dim,dtype=float)
    for token in _tokens(text):
        digest=hashlib.sha256(token.encode()).digest(); idx=int.from_bytes(digest[:4],"big")%dim; vec[idx]+=1 if digest[4]%2 else -1
    norm=np.linalg.norm(vec); normalized=vec/norm if norm else vec
    return [float(value) for value in normalized]
async def embed_cached(text:str)->tuple[list[float],bool,str]:
    key=hashlib.sha256(f"{text}|{settings().embedding_model}|{settings().embedding_dim}".encode()).hexdigest()
    cached=await repo.cache_get(key)
    if cached is not None:return cached,True,key
    vec=local_embedding(text); await repo.cache_put(key,settings().embedding_model,vec); return vec,False,key

async def chunk_document(raw:RawDoc)->tuple[list[Chunk],dict[str,list[float]]]:
    chunks=[]; vectors={}; current="other"
    for idx,b in enumerate(raw.blocks):
        for name,pat in SECTION_PATTERNS.items():
            if re.search(pat,b.text,re.I) and len(b.text)<80: current=name; break
        text=b.text
        pieces=[text[i:i+800] for i in range(0,len(text),700)] or [text]
        for part_no,piece in enumerate(pieces):
            vector,hit,key=await embed_cached(piece); cid=f"{raw.resume_id}#c{idx:03d}_{part_no}"
            start=b.char_start+part_no*700; end=min(b.char_end,start+len(piece))
            chunks.append(Chunk(chunk_id=cid,resume_id=raw.resume_id,section=current,text=piece,block_ids=[b.block_id],char_start=start,char_end=end,token_len=max(1,len(piece)//3),embedding_model=settings().embedding_model,embedding_sha=key,cache_hit=hit)); vectors[cid]=vector
    return chunks,vectors

async def hybrid_retrieve(jd:JDProfile,chunks:list[Chunk],vectors:dict[str,list[float]],top_k:int=4)->list[Evidence]:
    corpus=[_tokens(c.text) for c in chunks]; bm=BM25Okapi(corpus); output=[]
    for req in jd.must_have+jd.nice_to_have:
        bm_scores=bm.get_scores(_tokens(req.query)); query_vec=np.array(local_embedding(req.query)); dense=[float(np.dot(query_vec,np.array(vectors[c.chunk_id]))) for c in chunks]
        bm_rank=sorted(range(len(chunks)),key=lambda i:bm_scores[i],reverse=True); dense_rank=sorted(range(len(chunks)),key=lambda i:dense[i],reverse=True)
        fused={i:1/(60+bm_rank.index(i)+1)+1/(60+dense_rank.index(i)+1) for i in range(len(chunks))}
        for rank,i in enumerate(sorted(fused,key=lambda index:fused[index],reverse=True)[:top_k],1):
            c=chunks[i]; output.append(Evidence(requirement_id=req.id,chunk_id=c.chunk_id,quote=c.text,block_ids=c.block_ids,dense_score=dense[i],bm25_score=float(bm_scores[i]),rrf_score=fused[i],rank=rank))
    return output

class Reranker:
    """Extension contract from §0.3; reranking is intentionally outside the MVP."""
    async def rerank(self,query:str,evidence:list[Evidence])->list[Evidence]: raise NotImplementedError
