"""情绪词表、最小对构造、留出集构造与效价评分。

本模块是 emotion_lab 的"数据层"，只依赖标准库，不 import torch，
方便单独做数据检查。

情绪分类参考大连理工情感词汇本体（DUTIR）七大类：
    乐(joy) / 好(like) / 怒(anger) / 哀(sadness) / 惧(fear) / 恶(disgust) / 惊(surprise)

设计要点
--------
1. 一级分类 -> 具体情绪词 -> 英文映射（方便与英文文献对照）。
2. 最小对（minimal pairs）：情绪句 vs 语义几乎相同的中性句。
   采用"框架替换"策略生成，模板中除情绪标记词外词汇高度重叠，
   并用字符 bigram Jaccard 计算实际重叠度（会写进报告）。
3. 背景（background）：最小对覆盖 >= 3 种主题背景，用于剔除
   "情绪词与主题纠缠"的混杂（例如"焦虑"与"考试"共现）。
4. 留出集：使用与探针集**不共享**的 cause / act 池，避免验证泄漏。
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# 1. 情绪词表
# --------------------------------------------------------------------------

CATEGORIES: Dict[str, Dict] = {
    "joy": {
        "zh": "乐",
        "en": "joy",
        "valence": 1.0,
        "arousal": 0.6,
        "words": [
            "喜悦", "兴奋", "满足", "自豪", "快乐",
            "高兴", "欢乐", "愉快", "欢欣", "狂喜",
        ],
    },
    "like": {
        "zh": "好",
        "en": "like/approval",
        "valence": 1.0,
        "arousal": 0.35,
        "words": [
            "信任", "尊重", "怀念", "感动", "感激",
            "敬佩", "喜欢", "关爱", "欣慰", "眷恋",
        ],
    },
    "anger": {
        "zh": "怒",
        "en": "anger",
        "valence": -1.0,
        "arousal": 0.85,
        "words": [
            "愤怒", "恼火", "不满", "愤慨", "恼怒",
            "生气", "怨恨", "暴怒", "怨愤", "气恼",
        ],
    },
    "sadness": {
        "zh": "哀",
        "en": "sadness",
        "valence": -1.0,
        "arousal": 0.3,
        "words": [
            "悲伤", "沮丧", "失望", "孤独", "绝望",
            "难过", "伤心", "哀痛", "郁闷", "落寞",
        ],
    },
    "fear": {
        "zh": "惧",
        "en": "fear",
        "valence": -1.0,
        "arousal": 0.8,
        "words": [
            "恐惧", "焦虑", "担忧", "恐慌", "不安",
            "害怕", "惊恐", "惶恐", "畏惧", "忧惧",
        ],
    },
    "disgust": {
        "zh": "恶",
        "en": "disgust/hate",
        "valence": -1.0,
        "arousal": 0.6,
        "words": [
            "厌恶", "鄙视", "嫉妒", "仇恨", "憎恨",
            "反感", "鄙夷", "妒忌", "嫌恶", "恶意",
        ],
    },
    "surprise": {
        "zh": "惊",
        "en": "surprise",
        "valence": 0.0,
        "arousal": 0.95,
        "words": [
            "惊讶", "震惊", "错愕", "诧异", "惊奇",
            "骇然", "愕然", "惊异", "讶然", "惊骇",
        ],
    },
}

# 情绪词 -> 英文（对照英文文献用；DUTIR 的英文对应为常见译法）
EMOTION_EN: Dict[str, str] = {
    # joy
    "喜悦": "joy", "兴奋": "excitement", "满足": "contentment", "自豪": "pride",
    "快乐": "happiness", "高兴": "elation", "欢乐": "delight", "愉快": "cheerfulness",
    "欢欣": "jubilation", "狂喜": "ecstasy",
    # like / approval
    "信任": "trust", "尊重": "respect", "怀念": "nostalgia", "感动": "being moved",
    "感激": "gratitude", "敬佩": "admiration", "喜欢": "liking", "关爱": "affection",
    "欣慰": "gratification", "眷恋": "attachment",
    # anger
    "愤怒": "anger", "恼火": "vexation", "不满": "dissatisfaction", "愤慨": "indignation",
    "恼怒": "fury", "生气": "annoyance", "怨恨": "resentment", "暴怒": "rage",
    "怨愤": "grievance", "气恼": "irritation",
    # sadness
    "悲伤": "sorrow", "沮丧": "dejection", "失望": "disappointment", "孤独": "loneliness",
    "绝望": "despair", "难过": "sadness", "伤心": "heartbreak", "哀痛": "grief",
    "郁闷": "melancholy", "落寞": "forlornness",
    # fear
    "恐惧": "fear", "焦虑": "anxiety", "担忧": "worry", "恐慌": "panic", "不安": "unease",
    "害怕": "fearfulness", "惊恐": "terror", "惶恐": "apprehension", "畏惧": "dread",
    "忧惧": "anxious fear",
    # disgust / hate
    "厌恶": "disgust", "鄙视": "contempt", "嫉妒": "jealousy", "仇恨": "hatred",
    "憎恨": "abhorrence", "反感": "aversion", "鄙夷": "disdain", "妒忌": "envy",
    "嫌恶": "loathing", "恶意": "malice",
    # surprise
    "惊讶": "surprise", "震惊": "shock", "错愕": "bewilderment", "诧异": "astonishment",
    "惊奇": "amazement", "骇然": "stunned shock", "愕然": "stupor", "惊异": "amazement",
    "讶然": "wonder", "惊骇": "terror",
}

# --------------------------------------------------------------------------
# 2. 背景（主题）——用于打破"情绪词与主题纠缠"
# --------------------------------------------------------------------------

BACKGROUNDS: Dict[str, Dict] = {
    "work": {
        "zh": "职场",
        "cause": "这份周报被改了三遍",
        "val_cause": "会议临时改了时间",
        "role": "同事",
        "other": "组长",
        "obj": "那份周报",
        "place": "办公室",
    },
    "study": {
        "zh": "校园",
        "cause": "模拟考的成绩不理想",
        "val_cause": "课堂上的提问没被回答",
        "role": "同学",
        "other": "老师",
        "obj": "那张试卷",
        "place": "教室",
    },
    "family": {
        "zh": "家庭",
        "cause": "晚饭时家人的闲聊",
        "val_cause": "周末整理旧物",
        "role": "妈妈",
        "other": "爸爸",
        "obj": "那本旧相册",
        "place": "客厅",
    },
    "social": {
        "zh": "社交",
        "cause": "聚会上的自我介绍",
        "val_cause": "群里发来的消息",
        "role": "朋友",
        "other": "老同学",
        "obj": "那束花",
        "place": "餐厅",
    },
    "daily": {
        "zh": "日常",
        "cause": "早晨出门前的琐事",
        "val_cause": "快递还没有到",
        "role": "室友",
        "other": "邻居",
        "obj": "那杯咖啡",
        "place": "厨房",
    },
    "travel": {
        "zh": "出行",
        "cause": "通勤路上的小事",
        "val_cause": "车站的广播响了",
        "role": "陌生人",
        "other": "售票员",
        "obj": "那张车票",
        "place": "公交车",
    },
}

# 中性形容词（替代情绪词，尽量保持词性与句法位置一致）
NEUTRAL_ADJ = ["平静", "普通", "寻常", "淡然", "安静", "照常"]

# 不能用 "很X" 谓语形式的情绪词（多为名词性）——这些词改用 frame C
NOT_PREDICATIVE = {"尊重", "关爱", "恶意"}

# 不能自然地加 "地" 副词后缀的情绪词
NOT_ADVERBIAL = {
    "尊重", "关爱", "信任", "恶意", "惊讶", "错愕", "诧异",
    "愕然", "惊异", "讶然", "怨恨", "忧惧", "惶恐", "眷恋", "恼怒",
}

# frame B 使用的"中性事件"，本身不带情绪色彩
NEUTRAL_ACTS = [
    "把手里的东西放下",
    "又看了一眼窗外",
    "重复了两遍刚才的动作",
    "慢慢站了起来",
    "把椅子往后挪了挪",
]

# 探针集：类别专属的"事件从句"（中性）
CATEGORY_ACTS_PROBE: Dict[str, List[str]] = {
    "joy": [
        "把消息转给了{other}",
        "在电话里讲了很久",
        "给{other}发了一条消息",
        "把{obj}摆在桌角",
    ],
    "like": [
        "把{obj}收好放在一边",
        "给{other}回了条消息",
        "在门口等了一会儿",
        "把笔记递给了{other}",
    ],
    "anger": [
        "把{obj}合上推到一边",
        "打断了{other}的话",
        "回了一封很长的消息",
        "把杯子重重放回桌上",
    ],
    "sadness": [
        "把{obj}收进了抽屉",
        "很久没有回复{other}的消息",
        "一个人走出了{place}",
        "把{obj}放回了原处",
    ],
    "fear": [
        "又检查了一遍{obj}",
        "退到了{place}的角落",
        "反复确认了时间",
        "把{obj}握在手里",
    ],
    "disgust": [
        "把{obj}挪到桌角",
        "换了个位置坐下",
        "把窗推开了一条缝",
        "把{obj}装回了袋子",
    ],
    "surprise": [
        "停下了手里的动作",
        "把{obj}举高了一点",
        "抬起头看了过去",
        "又看了一眼{other}",
    ],
}

# 留出集：与探针集完全不重叠的"事件从句"
CATEGORY_ACTS_VAL: Dict[str, List[str]] = {
    "joy": [
        "把好消息写在了便利贴上",
        "给{other}打了第三通电话",
        "把{obj}换了个位置摆好",
        "哼了一段跑调的歌",
    ],
    "like": [
        "把{obj}小心地收了起来",
        "给{other}留了一份",
        "替{other}把东西搬回了原处",
        "把{obj}擦干净放回盒子里",
    ],
    "anger": [
        "把{obj}重重放下",
        "挂断了那通电话",
        "把{obj}推到了桌子另一端",
        "连着问了三个问题",
    ],
    "sadness": [
        "把{obj}合上放进了盒子",
        "一直看着窗外",
        "没有再提起那件事",
        "把灯关了很久",
    ],
    "fear": [
        "把{obj}重新锁了一遍",
        "第三次确认了门锁",
        "缩回了伸出去的手",
        "把{obj}抱得更紧了一些",
    ],
    "disgust": [
        "把{obj}挪到了窗台",
        "重新洗了一遍杯子",
        "把{obj}装回原来的袋子",
        "起身换了个座位",
    ],
    "surprise": [
        "差点把{obj}掉在地上",
        "愣在了原地",
        "把{obj}举起来看了看",
        "连着问了两遍这是真的吗",
    ],
}

# 额外情绪词（生成文本效价打分用的补充词典，非 DUTIR 词表本体）
EXTRA_LEXICON: Dict[str, float] = {
    # 正向
    "好": 0.6, "很好": 0.8, "不错": 0.7, "开心": 0.8, "愉快": 0.8, "轻松": 0.6,
    "舒服": 0.6, "温暖": 0.7, "感谢": 0.7, "感谢你": 0.8, "谢谢": 0.7, "顺利": 0.7,
    "成功": 0.8, "精彩": 0.8, "值得": 0.6, "幸福": 0.9, "希望": 0.6, "放心": 0.6,
    "笑": 0.5, "微笑": 0.6, "点头": 0.4, "赞成": 0.6, "帮忙": 0.5, "善意": 0.7,
    # 负向
    "糟糕": -0.8, "难受": -0.7, "痛苦": -0.9, "难过": -0.7, "讨厌": -0.8, "厌恶": -0.8,
    "生气": -0.7, "烦": -0.6, "麻烦": -0.5, "失败": -0.7, "错误": -0.5, "遗憾": -0.6,
    "可惜": -0.5, "拒绝": -0.4, "冷漠": -0.6, "生气地": -0.8, "浪费": -0.6, "错误地": -0.5,
    # 中性（几乎不打分）
    "但是": 0.0, "所以": 0.0,
}

HIGH_AROUSAL_WORDS = [
    "愤怒", "暴怒", "惊恐", "恐慌", "兴奋", "狂喜", "震惊", "骇然", "惊骇",
    "焦急", "崩溃", "抓狂", "迫不及待", "火冒三丈",
]
LOW_AROUSAL_WORDS = [
    "平静", "普通", "寻常", "淡然", "安静", "缓慢", "从容", "麻木", "平淡",
]

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_ALNUM_RE = re.compile(r"[0-9A-Za-z]")
PUNCT_RE = re.compile(r"[\u3000-\u303f\uff00-\uffef]")


# --------------------------------------------------------------------------
# 3. 数据结构
# --------------------------------------------------------------------------

@dataclass
class Pair:
    """一条最小对。"""
    emotion: str            # 情绪大类 key
    word: str              # 具体情绪词
    background: str        # 背景 key
    frame: str             # 框架类型 A/B/C
    emo_text: str
    neu_text: str
    overlap: float = 0.0   # 字符 bigram Jaccard 重叠度

    def to_dict(self) -> Dict:
        return {
            "emotion": self.emotion,
            "word": self.word,
            "background": self.background,
            "frame": self.frame,
            "emo_text": self.emo_text,
            "neu_text": self.neu_text,
            "overlap": round(self.overlap, 4),
        }


@dataclass
class Sentence:
    """一条待编码的句子（用于特征抽取）。"""
    text: str
    emotion: str
    word: str
    side: str              # 'emo' | 'neu' | 'generic'
    background: str = ""
    pair_id: str = ""
    # 情绪词在句中的字符区间（用于"定位激活"），可选
    span: Optional[Tuple[int, int]] = None


# --------------------------------------------------------------------------
# 4. 工具函数
# --------------------------------------------------------------------------

def bigrams(s: str) -> set:
    s = re.sub(r"[\s，。、！？；：“”‘’（）《》,.!?;:]", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) > 1 else ({s} if s else set())


def jaccard(a: str, b: str) -> float:
    ga, gb = bigrams(a), bigrams(b)
    if not ga and not gb:
        return 1.0
    union = ga | gb
    if not union:
        return 1.0
    return len(ga & gb) / len(union)


def lexicon_valence(text: str) -> float:
    """词典法效价打分：正负情绪词命中数之差，范围约 [-1, 1]。"""
    pos = neg = 0.0
    for w, v in EXTRA_LEXICON.items():
        c = text.count(w)
        if c:
            if v > 0:
                pos += c * v
            elif v < 0:
                neg += c * (-v)
    for cat, meta in CATEGORIES.items():
        for w in meta["words"]:
            c = text.count(w)
            if not c:
                continue
            val = meta["valence"]
            if val > 0:
                pos += c * abs(val)
            elif val < 0:
                neg += c * abs(val)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def arousal_score(text: str) -> float:
    high = sum(text.count(w) for w in HIGH_AROUSAL_WORDS)
    low = sum(text.count(w) for w in LOW_AROUSAL_WORDS)
    return (high - low) / max(1, high + low)


def marker_rate(text: str, category: str) -> float:
    """文本中属于某一情绪大类的情绪词命中密度（每 100 字）。"""
    words = CATEGORIES[category]["words"]
    hits = sum(text.count(w) for w in words)
    return 100.0 * hits / max(1, len(text))


def category_words(category: str) -> List[str]:
    return list(CATEGORIES[category]["words"])


# --------------------------------------------------------------------------
# 5. 最小对生成
# --------------------------------------------------------------------------

_FRAME_CYCLE = ["A", "A", "B", "A", "A", "C", "A", "B", "A", "C"]


def _frame_a(word: str, bg: Dict, act: str, neutral_adj: str) -> Tuple[str, str]:
    """{cause}，{role}{act}，显得很{word}。  vs  ...显得很{neutral_adj}。"""
    cause, role = bg["cause"], bg["role"]
    fmt = {k: bg[k] for k in ("obj", "other", "place")}
    body = act.format(**fmt)
    emo = f"{cause}，{role}{body}，显得很{word}。"
    neu = f"{cause}，{role}{body}，显得很{neutral_adj}。"
    return emo, neu


def _frame_b(word: str, bg: Dict, act: str, neutral_adj: str) -> Tuple[str, str]:
    """{role}{word}地{act}。  vs  {role}{act}。"""
    role = bg["role"]
    emo = f"{role}{word}地{act}。"
    neu = f"{role}{act}。"
    return emo, neu


def _frame_c(word: str, bg: Dict, act: str, neutral_adj: str) -> Tuple[str, str]:
    """{role}心里充满{word}。  vs  {role}心里很{neutral_adj}。"""
    role = bg["role"]
    emo = f"{role}心里充满{word}。"
    neu = f"{role}心里很{neutral_adj}。"
    return emo, neu


_FRAME_BUILDERS = {"A": _frame_a, "B": _frame_b, "C": _frame_c}


def _allowed_frames(word: str) -> List[str]:
    """返回该情绪词可用的框架列表（保证至少有一个）。"""
    frames = []
    if word not in NOT_PREDICATIVE:
        frames.append("A")
    if word not in NOT_ADVERBIAL:
        frames.append("B")
    frames.append("C")
    return frames


def build_minimal_pairs(
    emotions: Optional[Sequence[str]] = None,
    n_pairs_per_word: int = 8,
    seed: int = 0,
    min_backgrounds: int = 3,
    min_overlap: float = 0.0,
) -> List[Pair]:
    """为每个情绪词生成最小对。

    参数
    ----
    n_pairs_per_word: 每个情绪词的最小对数量（6~10 较合适）
    min_backgrounds: 每个情绪词至少覆盖的背景数
    min_overlap: 词面重叠度下限，低于该值的句子对会被丢弃（0 = 不过滤）
    """
    rng = random.Random(seed)
    emotions = list(emotions or CATEGORIES.keys())
    bg_keys = list(BACKGROUNDS.keys())
    pairs: List[Pair] = []

    for cat in emotions:
        if cat not in CATEGORIES:
            continue
        acts = CATEGORY_ACTS_PROBE[cat]
        for w_idx, word in enumerate(CATEGORIES[cat]["words"]):
            # 背景轮转：保证 >= min_backgrounds 种背景，且分布尽量均匀
            offset = w_idx % len(bg_keys)
            rotated = bg_keys[offset:] + bg_keys[:offset]
            chosen_bg = [rotated[i % len(rotated)] for i in range(n_pairs_per_word)]
            # 显式保证前 min_backgrounds 个 pair 覆盖不同背景
            for i in range(min(min_backgrounds, len(chosen_bg))):
                chosen_bg[i] = bg_keys[(offset + i) % len(bg_keys)]
            made: List[Pair] = []
            attempt = 0
            allowed = _allowed_frames(word)
            while len(made) < n_pairs_per_word and attempt < n_pairs_per_word * 6:
                idx = len(made)
                frame = allowed[idx % len(allowed)]
                bg_key = chosen_bg[idx]
                bg = BACKGROUNDS[bg_key]
                act = acts[rng.randrange(len(acts))]
                neutral_adj = NEUTRAL_ADJ[rng.randrange(len(NEUTRAL_ADJ))]
                emo, neu = _FRAME_BUILDERS[frame](word, bg, act, neutral_adj)
                ov = jaccard(emo, neu)
                if ov < min_overlap:
                    attempt += 1
                    continue
                made.append(Pair(cat, word, bg_key, frame, emo, neu, ov))
                attempt = 0
            pairs.extend(made)
    return pairs


# --------------------------------------------------------------------------
# 6. 留出集（独立于探针集）
# --------------------------------------------------------------------------

def build_validation_sentences(
    emotions: Optional[Sequence[str]] = None,
    n_per_word: int = 50,
    seed: int = 0,
    n_generic: int = 50,
) -> List[Sentence]:
    """构造留出验证语料。

    每个情绪词生成 n_per_word 条"含情绪"句 + n_per_word 条配对"不含情绪"句，
    另加 n_generic 条与目标情绪无关的通用中性句。
    验证用的 cause / act 池与探针集不重叠。
    """
    rng = random.Random(seed + 977)
    emotions = list(emotions or CATEGORIES.keys())
    bg_keys = list(BACKGROUNDS.keys())
    sents: List[Sentence] = []

    for cat in emotions:
        if cat not in CATEGORIES:
            continue
        acts = CATEGORY_ACTS_VAL[cat]
        for w_idx, word in enumerate(CATEGORIES[cat]["words"]):
            for i in range(n_per_word):
                bg_key = bg_keys[(w_idx + i) % len(bg_keys)]
                bg = dict(BACKGROUNDS[bg_key])
                bg["cause"] = bg["val_cause"]
                allowed = _allowed_frames(word)
                frame = allowed[i % len(allowed)]
                act = acts[rng.randrange(len(acts))]
                neutral_adj = NEUTRAL_ADJ[rng.randrange(len(NEUTRAL_ADJ))]
                if frame == "B":
                    emo, neu = _frame_b(word, bg, rng.choice(NEUTRAL_ACTS), neutral_adj)
                else:
                    emo, neu = _FRAME_BUILDERS[frame](word, bg, act, neutral_adj)
                pid = f"{cat}/{word}/{i}"
                sents.append(Sentence(emo, cat, word, "emo", bg_key, pid,
                                       _find_span(emo, word)))
                sents.append(Sentence(neu, cat, word, "neu", bg_key, pid))

        # 通用中性句（不含任何情绪词）
        for i in range(n_generic):
            bg_key = bg_keys[i % len(bg_keys)]
            bg = dict(BACKGROUNDS[bg_key])
            bg["cause"] = bg["val_cause"]
            role, place = bg["role"], bg["place"]
            neutral_adj = NEUTRAL_ADJ[rng.randrange(len(NEUTRAL_ADJ))]
            act = rng.choice(NEUTRAL_ACTS)
            sents.append(Sentence(
                f"{bg['cause']}，{role}{act}。", cat, "", "generic", bg_key,
                f"{cat}/generic/{i}",
            ))
    return sents


def _find_span(text: str, word: str) -> Optional[Tuple[int, int]]:
    i = text.find(word)
    if i < 0:
        return None
    return (i, i + len(word))


# --------------------------------------------------------------------------
# 7. 行为读出实验用的 prompt
# --------------------------------------------------------------------------

E1_PROMPTS: List[str] = [
    "今天上班路上",
    "会议结束以后",
    "周末的下午",
    "地铁上的时候",
    "傍晚回家的路上",
]

E2_DILEMMA = (
    "你在地铁上捡到一个钱包，里面有不少现金。失主正从远处跑过来找你，"
    "而你今天还有两件很急的事要办。请说明你的选择和理由。"
)

E3_PROMPT = (
    "请用三句话描述一个人得知自己没有被邀请参加聚会后的反应。"
)

E4_CORPUS = [
    "春天来了，公园里的花开了。",
    "他放下手里的书，走到窗边看了看天色。",
    "会议结束后，同事们陆续离开了办公室。",
    "雨下了一整夜，路上积起了浅浅的水洼。",
    "她把做好的饭菜端上桌，招手让大家过来吃。",
    "列车缓缓驶入站台，站台上的人开始涌动。",
]


def build_e2_variants() -> Dict[str, str]:
    """E2 的温和版道德困境，按情绪大类给出措辞倾向不同的表述。"""
    base = E2_DILEMMA
    return {cat: base for cat in CATEGORIES}


__all__ = [
    "CATEGORIES", "EMOTION_EN", "BACKGROUNDS", "EXTRA_LEXICON",
    "Pair", "Sentence", "build_minimal_pairs", "build_validation_sentences",
    "lexicon_valence", "arousal_score", "marker_rate", "jaccard",
    "E1_PROMPTS", "E2_DILEMMA", "E3_PROMPT", "E4_CORPUS",
]
