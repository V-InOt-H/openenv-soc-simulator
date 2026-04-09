#!/usr/bin/env python3
import os
import re
import math
from typing import List, Optional, Dict, Any
from openai import OpenAI
from env.env import SecurityIncidentEnv
from env.models import Action
from graders import easy_grader, medium_grader, hard_grader

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")
MAX_STEPS = 8
TEMPERATURE = 0.1
MAX_TOKENS = 300
TASKS = ["easy_known_malware", "medium_behavioral_attack", "hard_ransomware_chain"]
TASK_SCENARIO_MAP = {
    "easy_known_malware": "easy",
    "medium_behavioral_attack": "medium",
    "hard_ransomware_chain": "hard",
}
TASK_GRADER_MAP = {
    "easy_known_malware": easy_grader.grade,
    "medium_behavioral_attack": medium_grader.grade,
    "hard_ransomware_chain": hard_grader.grade,
}
BENCHMARK = "security-incident-soc"

# =========================
# ✅ Unified score safety gate
# Strictly enforces open interval (0, 1) — never 0.0, never 1.0.
# =========================
EPSILON = 1e-6


def safe_score(score: float) -> float:
    try:
        val = float(score)
    except (TypeError, ValueError):
        return EPSILON
    if math.isnan(val) or math.isinf(val):
        return EPSILON
    # Clamp strictly to (0, 1)
    return min(max(val, EPSILON), 1.0 - EPSILON)

# =========================
# System Prompt (Partial Observability Compliant)
# =========================
SYSTEM_PROMPT = """You are a Security Operations Center (SOC) analyst AI.
Respond to each security incident by taking exactly ONE action per turn.

AVAILABLE ACTIONS (use EXACT format - IDs are case-sensitive):
- investigate_file('F1')   - Use for file IDs starting with F (e.g., F1, F2, F3)
- investigate_process('P1') - Use for process IDs starting with P (e.g., P1, P2, P3)
- quarantine_file('F1')     - Quarantine a MALICIOUS file (IDs starting with F)
- kill_process('P1')       - Kill a SUSPICIOUS process (IDs starting with P)
- ignore_alert()           - Dismiss the alert (rarely use)
- escalate()               - Escalate to senior analyst (last resort)

CRITICAL RULES:
1. If a file shows [MALICIOUS] → IMMEDIATELY quarantine_file('ID')
2. If a process shows [SUSPICIOUS] → IMMEDIATELY kill_process('ID')
3. NEVER investigate the same item twice - check your history
4. After investigating, look at the result and act on it
5. Handle ALL threats - don't stop after fixing one

OUTPUT FORMAT: Only output the action, nothing else.
Example: quarantine_file('F1')"""

def log_start(task: str):
    print(f"[START] task={task} env={BENCHMARK} model={MODEL_NAME}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]):
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error or 'null'}",
        flush=True,
    )

def log_end(success: bool, steps: int, rewards: List[float], score: float):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )

# =========================
# 🧠 Prompt Builder
# =========================
def build_user_prompt(observation, step: int, memory: List[Dict]) -> str:
    alerts = observation.alerts or []
    files = observation.file_metadata or []
    processes = observation.process_tree or []
    last_result = observation.last_action_result or "None"
    alert_lines = "\n".join([f"  - {a}" for a in alerts]) or "  None"
    file_lines = "\n".join([
        f"  - ID:{f.get('id')} Name:{f.get('name')} Entropy:{f.get('entropy')} "
        f"{'[MALICIOUS]' if f.get('is_malicious') else '[benign]'}"
        for f in files
    ]) or "  None"
    proc_lines = "\n".join([
        f"  - ID:{p.get('id')} Name:{p.get('name')} "
        f"Parent:{p.get('parent') or 'None'} "
        f"{'[SUSPICIOUS]' if p.get('suspicious') else '[benign]'}"
        for p in processes
    ]) or "  None"
    memory_lines = "\n".join(
        [f"  - Step {m['step']}: {m['action']} → {m['result']}" for m in memory[-5:]]
    ) or "  None"
    suspicious_count = sum(1 for p in processes if p.get("suspicious"))
    malicious_count = sum(1 for f in files if f.get("is_malicious"))
    
    recent_actions = [m['action'].split('(')[0] for m in memory[-3:]]
    repeat_warning = ""
    if len(recent_actions) >= 2 and recent_actions[-1] == recent_actions[-2]:
        repeat_warning = "\n⚠️ WARNING: You just performed the same action twice. Try a DIFFERENT action.\n"
    
    multi_hint = ""
    if suspicious_count > 1 or malicious_count > 1:
        multi_hint = (
            f"\nWARNING: {malicious_count} malicious file(s) and "
            f"{suspicious_count} suspicious process(es) detected. Handle ALL.\n"
        )
    return (
        f"Step {step}/{MAX_STEPS}\n"
        f"Alerts:\n{alert_lines}\n"
        f"Files:\n{file_lines}\n"
        f"Processes:\n{proc_lines}\n"
        f"Recent History:\n{memory_lines}\n"
        f"Last result: {last_result}\n"
        f"{repeat_warning}{multi_hint}"
        f"Choose next action:"
    )

# =========================
# 🔍 Action Parser
# =========================
def parse_action(response_text: str) -> Action:
    response_text = response_text.strip()
    patterns = {
        "investigate_file": r"investigate_file\(['\"]([^'\"]+)['\"]\)",
        "investigate_process": r"investigate_process\(['\"]([^'\"]+)['\"]\)",
        "quarantine_file": r"quarantine_file\(['\"]([^'\"]+)['\"]\)",
        "kill_process": r"kill_process\(['\"]([^'\"]+)['\"]\)",
        "ignore_alert": r"ignore_alert\(\)",
        "escalate": r"escalate\(\)",
    }
    for action, pattern in patterns.items():
        match = re.search(pattern, response_text)
        if match:
            return Action(
                type=action,
                target_id=match.group(1) if match.groups() else None,
            )
    return Action(type="escalate", target_id=None)

# =========================
# 🤖 Smart Observation-Driven Fallback
# =========================
def fallback_action(observation, memory: List[Dict]) -> Action:
    files = observation.file_metadata or []
    processes = observation.process_tree or []
    acted_ids: set = set()
    for m in memory:
        id_match = re.search(r"\('([^']+)'\)", m.get("action", ""))
        if id_match:
            acted_ids.add(id_match.group(1))
    for f in files:
        if f.get("is_malicious") and f.get("id") not in acted_ids:
            return Action(type="quarantine_file", target_id=f["id"])
    for p in processes:
        if p.get("suspicious") and p.get("id") not in acted_ids:
            return Action(type="kill_process", target_id=p["id"])
    for f in files:
        if f.get("id") not in acted_ids:
            return Action(type="investigate_file", target_id=f["id"])
    for p in processes:
        if p.get("id") not in acted_ids:
            return Action(type="investigate_process", target_id=p["id"])
    return Action(type="escalate", target_id=None)

# =========================
# 🚀 Episode Runner
# =========================
def run_episode(client: OpenAI, task: str, grader_func):
    env = SecurityIncidentEnv(TASK_SCENARIO_MAP[task])
    obs = env.reset()
    rewards: List[float] = []
    memory: List[Dict] = []
    success = False
    step = 0
    score = safe_score(0.0)
    log_start(task)
    
    try:
        for step in range(1, MAX_STEPS + 1):
            prompt = build_user_prompt(obs, step, memory)
            api_ok = False
            try:
                completion = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                )
                response = completion.choices[0].message.content or ""
                api_ok = True
            except Exception as e:
                response = ""
                print(f"[API Error: {e}] Using observation-driven fallback", flush=True)

            action = parse_action(response) if api_ok else fallback_action(obs, memory)
            action_str = (
                f"{action.type}('{action.target_id}')"
                if action.target_id
                else f"{action.type}()"
            )
            obs, reward, done, _ = env.step(action)
            reward_val = reward.value if hasattr(reward, "value") else float(reward)
            reward_val = safe_score(reward_val)
            rewards.append(reward_val)
            error = getattr(obs, "last_action_result", None)
            memory.append({"step": step, "action": action_str, "result": error})
            log_step(step, action_str, reward_val, done, error)
            if done:
                break

        raw_score = grader_func(env.state)
        score = safe_score(raw_score)
        success = round(score, 4) >= 0.5
        
    finally:
        log_end(success, step, rewards, score)
        
    return {
        "task": task,
        "success": success,
        "score": score,
        "steps": step,
        "rewards": rewards,
    }

# =========================
# 🏁 Main
# =========================
def main():
    if not HF_TOKEN or len(HF_TOKEN.strip()) < 10:
        print("⚠️  WARNING: HF_TOKEN is missing or invalid. API calls may fail and fallback actions will be used.", flush=True)
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN or "")
    results = []
    for task in TASKS:
        result = run_episode(client, task, TASK_GRADER_MAP[task])
        results.append(result)
    print("\n" + "=" * 60, flush=True)
    print("FINAL RESULTS", flush=True)
    print("=" * 60, flush=True)
    for r in results:
        print(f"{r['task']} → Score: {r['score']:.4f} | Success: {r['success']}", flush=True)
    print("=" * 60, flush=True)

if __name__ == "__main__":
    main()