import json
d = json.load(open("simulator_2024_two_laws.json"))
print(json.dumps(d, indent=1)[:6000])
