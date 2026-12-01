"""Tweet tokenizer.

Steps, in this order:
  1. html.unescape                       (&amp; -> &)
  2. lowercase
  3. strip a leading "rt" retweet marker (and a following ":")
  4. URLs      -> <url>
  5. @mentions -> <user>
  6. #tag      -> <hashtag> tag          (keeps the word)
  7. numbers (3, 3,000, 7.5) -> <num>
  8. tokens = placeholders | words (\\w+ with an optional apostrophe part) | ! and ?
     Everything else (other punctuation, emoji) is dropped.

Placeholders are protected from step 8 by temporarily replacing them with private-use characters,
so "<url>" survives as one token instead of being split into "url".
"""
from __future__ import annotations

import html
import re

_URL = re.compile(r"(?:https?://|www\.)\S+")
_USER = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?![\w])")
_RT = re.compile(r"^\s*rt\b\s*:?\s*")
_APOS = str.maketrans({"’": "'", "‘": "'", "`": "'"})

# Private-use code points stand in for placeholders during word tokenisation.
_SLOTS = {"url": "", "user": "", "hashtag": "", "num": ""}


class TweetTokenizer:
    def __init__(self, lowercase: bool = True, strip_rt: bool = True, url_token: str = "<url>",
                 user_token: str = "<user>", number_token: str = "<num>", hashtag_token: str = "<hashtag>",
                 keep_punct: str = "!?"):
        self.lowercase = lowercase
        self.strip_rt = strip_rt
        self.tokens = {"url": url_token, "user": user_token, "hashtag": hashtag_token, "num": number_token}
        self.keep_punct = keep_punct or ""
        punct = "".join(re.escape(c) for c in self.keep_punct)
        slots = "".join(_SLOTS.values())
        parts = [f"[{slots}]", r"\w+(?:'\w+)?"]
        if punct:
            parts.append(f"[{punct}]")
        self._token_re = re.compile("|".join(parts))
        self._unslot = {v: self.tokens[k] for k, v in _SLOTS.items()}

    @classmethod
    def from_config(cls, cfg: dict) -> "TweetTokenizer":
        t = cfg.get("tokenizer", {})
        return cls(lowercase=t.get("lowercase", True), strip_rt=t.get("strip_rt", True),
                   url_token=t.get("url_token", "<url>"), user_token=t.get("user_token", "<user>"),
                   number_token=t.get("number_token", "<num>"), hashtag_token=t.get("hashtag_token", "<hashtag>"),
                   keep_punct=t.get("keep_punct", "!?"))

    def __call__(self, text: str) -> list[str]:
        if not text:
            return []
        s = html.unescape(str(text)).translate(_APOS)
        # Private-use characters in the raw text would collide with the placeholder slots.
        s = re.sub("[-]", " ", s)
        if self.lowercase:
            s = s.lower()
        if self.strip_rt:
            s = _RT.sub("", s, count=1)
        s = _URL.sub(f" {_SLOTS['url']} ", s)
        s = _USER.sub(f" {_SLOTS['user']} ", s)
        s = _HASHTAG.sub(lambda m: f" {_SLOTS['hashtag']} {m.group(1)} ", s)
        s = _NUMBER.sub(f" {_SLOTS['num']} ", s)
        return [self._unslot.get(t, t) for t in self._token_re.findall(s)]
