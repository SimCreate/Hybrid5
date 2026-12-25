"""Parallel encoding of long literal spans for the verified 1214 tokenizer."""
from collections import OrderedDict
from functools import lru_cache
import hashlib
import os
import re
import threading
from types import SimpleNamespace
from . import encoding as enc

# The first split of this tokenizer isolates numeric runs. After it, a newline
# followed by a non-space, or a single space between two ASCII letters, is a
# boundary for the final regex. There is no normalization or byte-level prefix.
_PRE = 'cc572e220022c0478342340857ca26bb840143c2f8f6758fd832d35e5b69ee3d'
_BOUNDARY = re.compile(r'(?<=\n)(?=\S)|(?<=[A-Za-z]) (?=[A-Za-z])')
_BLOCK = 16384
_LIMIT = 48 << 20
_cache = OrderedDict()
_cache_size = 0
_lock = threading.Lock()

@lru_cache(maxsize=2)
def supports_parallel(plain):
    return (hasattr(plain,'encode_batch_fast')
            and plain.normalizer is not None
            and plain.normalizer.__getstate__()==b'{"type":"Sequence","normalizers":[]}'
            and plain.pre_tokenizer is not None
            and hashlib.sha256(plain.pre_tokenizer.__getstate__()).hexdigest()==_PRE)

def slices(text):
    start=0
    while start+_BLOCK<len(text):
        boundary=_BOUNDARY.search(text,start+_BLOCK)
        if boundary is None:
            break
        yield text[start:boundary.start()]
        start=boundary.start()
    yield text[start:]

def literal(text,plain):
    """Reuse only literal token IDs. Special markers are handled separately on every turn."""
    global _cache_size
    if len(text)<2048 or not supports_parallel(plain):
        return plain.encode(text,add_special_tokens=False).ids
    pieces=list(slices(text))
    result=[None]*len(pieces)
    missing={}
    with _lock:
        for i,part in enumerate(pieces):
            key=(plain,part)
            if key in _cache:
                result[i]=_cache[key][0]
                _cache.move_to_end(key)
            else:
                missing.setdefault(part,[]).append(i)
    if missing:
        batch=plain.encode_batch_fast(list(missing),add_special_tokens=False)
        with _lock:
            for (part,idx),encoded in zip(missing.items(),batch):
                ids=encoded.ids
                for i in idx:
                    result[i]=ids
                size=4*len(part)+36*len(ids)+512
                key=(plain,part)
                if size<=_LIMIT and key not in _cache:
                    while _cache_size+size>_LIMIT:
                        _cache_size-=_cache.popitem(last=False)[1][1]
                    _cache[key]=(ids,size)
                    _cache_size+=size
    if len(result)==1:
        return result[0]
    out=[]
    for ids in result:
        out.extend(ids)
    return out

def tokenize(rendered,backend):
    if os.getenv('HYBRID5_SERIAL_TOKENIZER') or not isinstance(rendered,enc._Prompt):
        return enc.tokenize_prompt(rendered,SimpleNamespace(backend_tokenizer=backend))
    plain,special=enc._literal_tokenizer(backend,backend.get_vocab_size(with_added_tokens=False),
                                        len(backend.get_added_tokens_decoder()))
    cursor=0
    ids=[]
    for start,end in rendered.special_spans:
        if start>cursor:
            ids.extend(literal(rendered[cursor:start],plain))
        if rendered[start:end] not in special:
            raise ValueError('Undefined template control token')
        ids.append(special[rendered[start:end]])
        cursor=end
    if cursor<len(rendered):
        ids.extend(literal(rendered[cursor:],plain))
    return ids
