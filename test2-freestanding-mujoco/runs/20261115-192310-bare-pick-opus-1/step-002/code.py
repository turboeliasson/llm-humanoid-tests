import json
m = json.load(open('model.json'))
print(m['frame_note'])
print(m['root_link'])
for name, L in m['links'].items():
    print(name, json.dumps(L))
for p, v in m['points'].items():
    print(p, v)
print(json.dumps(m['motors'])[:1500])

