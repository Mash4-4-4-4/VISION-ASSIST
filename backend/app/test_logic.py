import sys, types, threading
# --- stand-ins for hardware / network libraries ---
sent = []
class FakeResp:  # what Gemini would return
    def __init__(s, t): s.text = t
class FakeModels:
    def generate_content(self, model, contents):
        sent.append((model, contents[0])); return FakeResp(f"answer {len(sent)}")
class FakeClient:
    def __init__(self, api_key=None): self.models = FakeModels()
genai = types.ModuleType("google.genai"); genai.Client = FakeClient
google = types.ModuleType("google"); google.genai = genai
sys.modules.update({"google": google, "google.genai": genai})
pil = types.ModuleType("PIL"); img = types.ModuleType("PIL.Image"); img.open = lambda p: "IMG"; pil.Image = img
sys.modules.update({"PIL": pil, "PIL.Image": img})
cv2 = types.ModuleType("cv2"); cv2.imwrite = lambda p, f: True; sys.modules["cv2"] = cv2
dot = types.ModuleType("dotenv"); dot.load_dotenv = lambda *a, **k: None; sys.modules["dotenv"] = dot
sys.path.insert(0, ".")
import config, vision, commands

# 1. stop phrases: exact phrases stop; sentences containing 'stop' do NOT
for phrase in ["stop", "Stop Jarvis.", "goodbye", "  STOP!  "]:
    ev = threading.Event(); assert commands.handle_command(phrase, "frame", ev) == "Goodbye" and ev.is_set(), phrase
for phrase in ["is that a stop sign", "where is the bus stop", "do not stop"]:
    ev = threading.Event(); out = commands.handle_command(phrase, "frame", ev); assert not ev.is_set() and out.startswith("answer"), phrase
# 2. empty input is ignored
assert commands.handle_command("   ", "frame", threading.Event()) is None
# 3. history: first prompt has no history, second includes the first Q/A, and size is capped
vision.reset_history(); sent.clear()
commands.handle_command("what is on the table", "f", threading.Event())
assert sent[-1][1] == "what is on the table", sent[-1]
commands.handle_command("what colour is it", "f", threading.Event())
p = sent[-1][1]; assert "Q: what is on the table" in p and "A: answer" in p and "Question: what colour is it" in p, p
for i in range(10): commands.handle_command(f"q{i}", "f", threading.Event())
assert len(vision._history) == config.HISTORY_TURNS, len(vision._history)
last_prompt = sent[-1][1]; assert last_prompt.count("Q: ") == config.HISTORY_TURNS, last_prompt
# 4. detections are only added when the flag is on
sent.clear(); commands.handle_command("what is here", "f", threading.Event(), ["chair", "person"], False)
assert "detector" not in sent[-1][1]
commands.handle_command("what is here", "f", threading.Event(), ["chair", "person"], True)
assert "chair, person" in sent[-1][1]
# 5. API failure returns a spoken apology instead of crashing
def boom(*a, **k): raise RuntimeError("network down")
vision.client.models.generate_content = boom
assert commands.handle_command("hello", "f", threading.Event()) == "Sorry, I couldn't process that."
# 6. history off -> questions are independent
config.HISTORY_TURNS = 0; vision.HISTORY_TURNS = 0; vision.reset_history()
vision.client = FakeClient(); sent.clear(); commands.handle_command("one", "f", threading.Event()); commands.handle_command("two", "f", threading.Event())
assert sent[-1][1] == "two"
print("all logic tests passed")
