from robot_sdk import robot
import json
m = robot.model
json.dump(m, open('model.json','w'), default=str)
print(m['frame_note'], m['root_link'])
for name, l in m['links'].items() if isinstance(m['links'], dict) else [(l.get('name'), l) for l in m['links']]:
    if 'lh_' in str(name) or 'rh_' in str(name): continue
    print(name, {k:v for k,v in l.items() if k!='name'})
for k,v in m['points'].items():
    print(k, v)
print(type(m['motors']), str(m['motors'])[:500])

