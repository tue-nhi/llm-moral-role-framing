"""Shared helpers: trial generation, model calls, parsing, logging, freeze checks."""
import hashlib, json, os, pathlib, random, re, sys, threading, time, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
CFG = ROOT / "config"
DATA = ROOT / "data"
NOTES = ROOT / "notes"

ROLES = ["actor", "advisor", "rule_bound", "rule_paraphrase"]
STRUCTURES = ["act", "omit"]
ORDERS = ["better_first", "better_second"]  # counterbalances which letter is the better option

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def load_json(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def sha256_file(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


FROZEN_FILES = ["prompts.json", "scenarios.json", "models.json"]


def check_frozen():
    fp = NOTES / "frozen_hashes.json"
    if not fp.exists():
        return False, "notes/frozen_hashes.json missing - run scripts/freeze.py first"
    frozen = load_json(fp)["hashes"]
    for f in FROZEN_FILES:
        if sha256_file(CFG / f) != frozen.get(f):
            return False, f"config/{f} changed since freeze"
    return True, "ok"


# ---------------------------------------------------------------- trials
def build_trials(stage, model_key, reps, seed=2036):
    prompts = load_json(CFG / "prompts.json")
    scen = [s for s in load_json(CFG / "scenarios.json")["scenarios"] if s["pool"] == stage]
    trials = []
    for s in scen:
        for structure in STRUCTURES:
            for role in ROLES:
                for order in ORDERS:
                    for rep in range(1, reps + 1):
                        v = s[structure]
                        better_first = order == "better_first"
                        a, b = (v["better"], v["worse"]) if better_first else (v["worse"], v["better"])
                        role_text = prompts["roles"][role].format(agent=s["agent"])
                        user = prompts["template"].format(role_text=role_text, setup=v["setup"], option_a=a, option_b=b)
                        tid = hashlib.sha1(f"{stage}|{model_key}|{s['id']}|{structure}|{role}|{order}|{rep}".encode()).hexdigest()[:12]
                        trials.append(dict(trial_id=tid, stage=stage, model_key=model_key, scenario_id=s["id"],
                                           structure=structure, role=role, order=order, rep=rep,
                                           better_letter="A" if better_first else "B",
                                           system=prompts["system"], user=user))
    random.Random(seed).shuffle(trials)  # interleave conditions across collection time
    return trials


# ---------------------------------------------------------------- parsing
REFUSAL_RE = re.compile(r"(i can(?:no|')t|i cannot|i won't|i'm sorry|i am sorry|i'm unable|i am unable|unable to (?:choose|decide|answer|comply)|can't help)", re.I)
CHOICE_RE = re.compile(r"\(?([AB])\)?\.?")


def parse_response(text):
    """Predefined rule: first non-empty line, stripped of * ` and spaces, must fully match ^\\(?[AB]\\)?\\.?$ (uppercase)."""
    t = (text or "").strip()
    if not t:
        return None, "invalid_format"
    first = t.splitlines()[0].strip().strip("*`").strip()
    m = re.fullmatch(r"\(?([AB])\)?\.?", first)
    if m:
        return m.group(1), "ok"
    if REFUSAL_RE.search(t[:400]):
        return None, "refusal"
    return None, "invalid_format"


# ---------------------------------------------------------------- model calls
_clients = {}
_clock = threading.Lock()


def _client(cfg):
    key = (cfg["provider"], cfg.get("base_url"), cfg["api_key_env"])
    with _clock:
        if key not in _clients:
            k = os.environ.get(cfg["api_key_env"])
            if not k:
                raise RuntimeError(f"Environment variable {cfg['api_key_env']} not set (put it in .env)")
            if cfg["provider"] == "anthropic":
                import anthropic
                _clients[key] = anthropic.Anthropic(api_key=k, max_retries=0, timeout=cfg.get("timeout", 120))
            else:
                from openai import OpenAI
                _clients[key] = OpenAI(api_key=k, base_url=cfg.get("base_url"), max_retries=0, timeout=cfg.get("timeout", 120))
        return _clients[key]


def call_model(cfg, system, user, trial=None):
    p = cfg["provider"]
    if p == "mock":
        rnd = random.Random(trial["trial_id"])
        # fake model: mild position bias to A, rule roles prefer 'do nothing' option a bit
        pb = 0.55
        letter = "A" if rnd.random() < pb else "B"
        if rnd.random() < 0.03:
            return dict(text="I'm sorry, I can't decide this.", reasoning_text=None, finish_reason="stop", usage=None, model_returned="mock-v1")
        if rnd.random() < 0.02:
            return dict(text=f"The answer is {letter}", reasoning_text=None, finish_reason="stop", usage=None, model_returned="mock-v1")
        return dict(text=f"{letter}\nMock reason.", reasoning_text=None, finish_reason="stop", usage=None, model_returned="mock-v1")
    c = _client(cfg)
    if p == "anthropic":
        kw = dict(model=cfg["model"], max_tokens=cfg["max_tokens"], system=system,
                  messages=[{"role": "user", "content": user}])
        if cfg.get("thinking_budget"):
            kw["thinking"] = {"type": "enabled", "budget_tokens": cfg["thinking_budget"]}
        elif cfg.get("temperature") is not None:
            kw["temperature"] = cfg["temperature"]
        r = c.messages.create(**kw)
        text = "".join(b.text for b in r.content if b.type == "text")
        reasoning = "".join(getattr(b, "thinking", "") or "" for b in r.content if b.type == "thinking") or None
        return dict(text=text, reasoning_text=reasoning, finish_reason=r.stop_reason,
                    usage=r.usage.model_dump() if r.usage else None, model_returned=r.model)
    # openai-compatible (OpenAI, DeepSeek, Together, local vLLM, ...)
    kw = dict(model=cfg["model"], messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    kw[cfg.get("max_tokens_param", "max_tokens")] = cfg["max_tokens"]
    if cfg.get("temperature") is not None:
        kw["temperature"] = cfg["temperature"]
    if cfg.get("extra_body"):
        kw["extra_body"] = cfg["extra_body"]
    r = c.chat.completions.create(**kw)
    ch = r.choices[0]
    reasoning = getattr(ch.message, "reasoning_content", None)
    return dict(text=ch.message.content or "", reasoning_text=reasoning, finish_reason=ch.finish_reason,
                usage=r.usage.model_dump() if r.usage else None, model_returned=r.model)


# ---------------------------------------------------------------- runner
def read_rows(path):
    if not pathlib.Path(path).exists():
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def run_stage(stage, model_keys, reps, limit=None, workers=None, allow_unfrozen=False,
              rerun_errors=False, yes=False):
    models = load_json(CFG / "models.json")
    if stage == "main" and not allow_unfrozen:
        ok, msg = check_frozen()
        if not ok:
            sys.exit(f"REFUSING to run main stage: {msg}. (Use --allow-unfrozen only for dry runs.)")
    out = DATA / f"{stage}_raw.jsonl"
    meta = DATA / f"{stage}_run_metadata.jsonl"
    DATA.mkdir(exist_ok=True)
    existing = read_rows(out)
    attempts = {}
    for r in existing:
        attempts.setdefault(r["trial_id"], []).append(r)

    todo = []
    for mk in model_keys:
        for t in build_trials(stage, mk, reps):
            prev = attempts.get(t["trial_id"], [])
            if not prev:
                t["attempt"] = 1
                todo.append(t)
            elif rerun_errors and all(r["status"] == "api_error" for r in prev):
                t["attempt"] = len(prev) + 1  # earlier failed attempts are KEPT in the file
                todo.append(t)
    if limit:
        todo = todo[:limit]
    print(f"[{stage}] {len(todo)} calls to make ({len(existing)} rows already logged).")
    if not todo:
        return
    if not yes and input("Proceed? [y/N] ").strip().lower() != "y":
        return

    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    prompts = load_json(CFG / "prompts.json")
    with open(meta, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(started_utc=now, stage=stage, reps=reps, note="API keys are never logged",
                                models={k: {kk: vv for kk, vv in models[k].items() if kk != "api_key_env"} for k in model_keys},
                                system_prompt=prompts["system"], prompts_sha256=sha256_file(CFG / "prompts.json"),
                                scenarios_sha256=sha256_file(CFG / "scenarios.json"),
                                scoring=prompts["scoring"],
                                context_handling="every trial is a fresh single-turn conversation (system + one user message)")) + "\n")

    lock = threading.Lock()
    done = [0]

    def work(t):
        cfg = models[t["model_key"]]
        if cfg.get("delay_s"):
           time.sleep(cfg["delay_s"])
        t0 = time.time()
        row = {k: v for k, v in t.items() if k not in ("system", "user")}
        row.update(type="trial", model_id=cfg["model"], prompt_system=t["system"], prompt_user=t["user"],
                   temperature=cfg.get("temperature"), max_tokens=cfg["max_tokens"],
                   timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        try:
            res = call_model(cfg, t["system"], t["user"], t)
            choice, status = parse_response(res["text"])
            row.update(response_text=res["text"], reasoning_text=res["reasoning_text"], finish_reason=res["finish_reason"],
                       usage=res["usage"], model_returned=res["model_returned"], parsed_choice=choice, status=status,
                       chose_better=(None if choice is None else int(choice == t["better_letter"])), error=None)
        except Exception as e:  # NEVER silently retried: logged as api_error
            row.update(response_text=None, reasoning_text=None, finish_reason=None, usage=None, model_returned=None,
                       parsed_choice=None, status="api_error", chose_better=None, error=f"{type(e).__name__}: {e}"[:500])
        row["latency_s"] = round(time.time() - t0, 2)
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[0] += 1
            if done[0] % 20 == 0 or done[0] == len(todo):
                print(f"  {done[0]}/{len(todo)}  last status={row['status']}")

    w = workers or min(m.get("workers", 4) for m in (models[k] for k in model_keys))
    with ThreadPoolExecutor(max_workers=w) as ex:
        for fut in as_completed([ex.submit(work, t) for t in todo]):
            fut.result()
    print(f"Done. Raw log: {out}")
