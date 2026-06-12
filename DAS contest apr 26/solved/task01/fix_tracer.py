import json

with open('solved/task01/submission.ipynb', 'r') as f:
    nb = json.load(f)

src2 = ''.join(nb['cells'][2]['source'])

# Add print_trace method to ToolTracer class
old_tracer = '''class ToolTracer:
    def __init__(self):
        self.calls = []
    def record(self, name, args, result=None):
        self.calls.append(ToolCallRecord(name=name, args=args, result=result))
    def called(self, name):
        return any(c.name == name for c in self.calls)'''

new_tracer = '''class ToolTracer:
    def __init__(self):
        self.calls = []
    def record(self, name, args, result=None):
        self.calls.append(ToolCallRecord(name=name, args=args, result=result))
    def called(self, name):
        return any(c.name == name for c in self.calls)
    def print_trace(self):
        print("=== Tool Call Trace ===")
        for i, c in enumerate(self.calls, 1):
            print(f"  {i}. {c.name}({json.dumps(c.args, ensure_ascii=False)[:80]})")
            if c.result is not None:
                print(f"     -> {json.dumps(c.result, ensure_ascii=False)[:100]}")
        print("=====================")'''

src2 = src2.replace(old_tracer, new_tracer)

if 'print_trace' not in src2:
    print("Warning: replacement didn't work, trying simpler fix")
    src2 += '\n\nclass ToolTracerExtended:\n    pass\n'

nb['cells'][2]['source'] = src2

with open('solved/task01/submission.ipynb', 'w') as f:
    json.dump(nb, f, indent=2)

print('Done')