"""Assert exact ID parity across proposed literal boundaries and tokenizer controls."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from openai_server import tok
from api1214 import encoding as enc,fast_tokenize as fast

plain,_=enc._literal_tokenizer(tok,tok.get_vocab_size(with_added_tokens=False),len(tok.get_added_tokens_decoder()))
assert fast.supports_parallel(plain)
def check(text):
    msg=enc.encode_messages([{'role':'user','content':text}],'chat',reasoning_effort=None)
    a=perf_counter()
    ids=enc.tokenize_prompt(msg,SimpleNamespace(backend_tokenizer=tok))
    b=perf_counter()
    once=fast.tokenize(msg,tok)
    c=perf_counter()
    again=fast.tokenize(msg,tok)
    d=perf_counter()
    assert once==again==ids,(len(text),len(ids),len(once))
    return len(ids),b-a,c-b,d-c
for lines in (4000, 12000, 32000):
    print(lines,check("def example(arg): return arg + 1\n" * lines),flush=True)
random.seed(473)
saved=fast._BLOCK
try:
    fast._BLOCK=97
    parts=['\t','  ', 'First name', 'Café', '99999','할머니','𐂯','?Hello!',' g', '\r\n','한글!','A\u0302',
            'モジ', ' ', '🧱', '\n','数学','원본<｜Assistant｜>','|---|','\u200b','.a','10.', '9.3e-2','bb e']
    for i in range(160):
        check(''.join(random.choices(parts,k=1700)))
finally:
    fast._BLOCK=saved
print('exact token IDs in 160 mixtures and all long prompts')
