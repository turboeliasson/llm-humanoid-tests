import json
m = json.load(open('model.json'))
for L in m['links']:
    if L.get('name','').startswith(('rh_','lh_')) and 'tip' not in L.get('name',''):
        # print compact for hand links
        j = L.get('joint')
        print(L['name'], L['parent'], L['pos_in_parent'], L['quat_wxyz_in_parent'], (j['name'], j['axis_in_link'], j['anchor_in_link']) if j else None)
        continue
    print(json.dumps(L))
for p, v in m['points'].items():
    print(p, v)
print(type(m['motors']), json.dumps(m['motors'])[:800])

