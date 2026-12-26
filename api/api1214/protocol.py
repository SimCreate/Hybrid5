"""Adapter for the checkpoint's own DeepSeek V4.1 1214 tokenizer and DSML grammar."""
import json
import uuid
from .fast_tokenize import tokenize
from tokenizers.decoders import DecodeStream
from . import encoding as enc
from .vision_bridge import ImageError

# Same aliases as the model's chat_template.jinja.
EFFORTS = {"minimal":50, "low":50, "medium":75, "high":75, "xhigh":75, "max":100}
CALLS = f"<{enc.dsml_token}{enc.tool_calls_block_name}>"
CLOSE = CALLS.replace("<", "</", 1)

def settings(req):
    opts = req.chat_template_kwargs or {}
    effort = req.reasoning_effort
    if effort is None:
        effort = opts.get("reasoning_effort", (req.reasoning or {}).get("effort"))
    active = req.enable_thinking
    if active is None:
        active = req.thinking if req.thinking is not None else opts.get("enable_thinking", opts.get("thinking",opts.get("thinking_mode")))
    if isinstance(active,dict):
        active = active["type"]
    if isinstance(active,str):
        active = {"enabled":True,"disabled":False,"thinking":True,"chat":False}[active]
    if isinstance(effort,str):
        effort = effort.lower()
        if effort.isdecimal():
            effort = int(effort)
        elif effort in ("none","off"):
            active,effort = False,None
        else:
            effort = EFFORTS[effort]
    if effort is not None and (type(effort) is not int or not 1 <= effort <= 100):
        raise ValueError("reasoning_effort must be 1..100 or a supported effort label")
    if active is None:
        active = effort is not None
    if type(active) is not bool:
        raise ValueError("Invalid thinking mode")
    return ("thinking",effort or 75) if active else ("chat",None)

def prompt(req,tok,images=None):
    mode,effort = settings(req)
    messages = []
    for m in req.messages:
        msg = m.model_dump(exclude_none=True)
        if msg["role"] == "developer":
            msg["role"] = "system"
        if msg["role"] not in ("user","system","assistant","tool"):
            raise ValueError("Invalid role")
        content = msg.setdefault("content","")
        if isinstance(content,list):
            if all(b.get("type") in ("text","input_text") for b in content):
                msg["content"] = "\n\n".join(b["text"] for b in content)
            else:
                if images is None or msg["role"] not in ("user", "tool"):
                    raise ImageError("Images require a user or tool message")
                blocks = []
                for block in content:
                    kind = block.get("type")
                    if kind in ("text","input_text"):
                        blocks.append({"type":"text","text":block["text"]})
                    elif kind in ("image","image_url"):
                        blocks.append(block)
                    else:
                        raise ImageError("Unsupported content block")
                msg["content"] = blocks
        if not msg.get("reasoning_content") and m.reasoning:
            msg["reasoning_content"] = m.reasoning
        messages.append(msg)
    choice = req.tool_choice or "auto"
    tools = [] if choice=="none" else (req.tools or [])
    if isinstance(choice,dict):
        tools = [t for t in tools if t["function"]["name"]==choice["function"]["name"]]
        choice = "required"
    if choice not in ("auto","none","required") or (choice=="required" and not tools):
        raise ValueError("Invalid tool_choice or missing selected tool")
    names = {t["name"] for t in enc.tools_from_openai_format(tools)}
    if tools:
        if messages[0]["role"]!="system":
            messages.insert(0,dict(role="system",content=""))
        messages[0]["tools"]=tools
        if choice=="required":
            messages[0]["content"]+="\nUse an available tool for this request."
        if not req.parallel_tool_calls:
            messages[0]["content"]+="\nCall at most one tool per turn."
    rendered,media=enc.encode_messages(messages,mode,reasoning_effort=effort,return_multi_modal_data=True)
    if images is not None:
        images.extend(media["images"])
    ids=tokenize(rendered,tok)
    return ids,mode,effort,names

class Completion:
    """Keep control tokens intact. Never emit incomplete tool arguments."""
    def __init__(self,tok,mode,names):
        self.tok=tok
        self.decoder=DecodeStream(skip_special_tokens=False)
        self.thinking=mode=="thinking"
        self.names=names
        self.pending=""
        self.block=None
        self.eos=False
        self.reason_tokens=0
        self.end_think=tok.token_to_id(enc.thinking_end_token)
        self.start_think=tok.token_to_id(enc.thinking_start_token)
        self.dsml=tok.token_to_id(enc.dsml_token)

    def feed(self,tid):
        if tid==1:
            self.eos=True
            return {}
        if tid==self.end_think:
            self.thinking=False
            return {}
        if tid==self.start_think:
            self.thinking=True
            return {}
        text=self.decoder.step(self.tok,tid) or ""
        if self.thinking:
            self.reason_tokens+=1
            return {"reasoning_content":text} if text else {}
        if self.block is not None:
            self.block.append(text)
            return {}
        if tid==self.dsml and not (self.names and self.pending.endswith("<")):
            raise ValueError("Unexpected DSML token")
        if self.names and tid==self.dsml and self.pending.endswith("<"):
            self.block=["<",text]
            self.pending=""
            return {}
        text=self.pending+text
        self.pending="<" if self.names and text.endswith("<") else ""
        if self.pending:
            text=text[:-1]
        return {"content":text} if text else {}

    def finish(self):
        if self.block is None:
            return ({"content":self.pending} if self.pending else {}),("stop" if self.eos else "length")
        block="".join(self.block).strip()
        if not block.endswith(CLOSE) and not self.eos:
            return {},"length"
        if not block.startswith(CALLS) or not block.endswith(CLOSE):
            raise ValueError("Malformed tool block")
        calls=enc.parse_message_from_completion_text("\n\n"+block+enc.eos_token,"chat")["tool_calls"]
        if not calls:
            raise ValueError("Empty tool block")
        for i,c in enumerate(calls):
            f=c["function"]
            if c.get("namespace"):
                f["name"]=c.pop("namespace")+"::"+f["name"]
            args=json.loads(f["arguments"])
            json.dumps(args,allow_nan=False)
            if f["name"] not in self.names or not isinstance(args,dict):
                raise ValueError("Unknown tool or invalid arguments")
            c.update(index=i,id="call_"+uuid.uuid4().hex[:24])
        return {"tool_calls":calls},"tool_calls"
