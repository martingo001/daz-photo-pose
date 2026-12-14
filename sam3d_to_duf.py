#!/usr/bin/env python3
"""SAM 3D Body BVH -> Genesis 8 pose .duf, reusando el retargeting de photo_to_pose.py."""
import json, math, re, sys
import numpy as np
sys.path.insert(0, '/home/hatch/workspace/proactivity/pose-tool')
from photo_to_pose import compute_pose, write_duf

def parse_bvh(path):
    text = open(path).read()
    hier, motion = text.split('MOTION')
    lines = [l.strip() for l in hier.splitlines() if l.strip()]
    joints, stack = [], []
    for l in lines:
        if l.startswith('ROOT ') or l.startswith('JOINT '):
            joints.append({'name': l.split()[1], 'parent': stack[-1] if stack else -1, 'children': []})
            if stack: joints[stack[-1]]['children'].append(len(joints)-1)
            stack.append(len(joints)-1)
        elif l.startswith('End Site'):
            joints.append({'name': 'EndSite', 'parent': stack[-1], 'children': []})
            joints[stack[-1]]['children'].append(len(joints)-1)
            stack.append(len(joints)-1)
        elif l.startswith('OFFSET'):
            joints[stack[-1]]['offset'] = np.array([float(x) for x in l.split()[1:4]])
        elif l.startswith('CHANNELS'):
            joints[stack[-1]]['channels'] = l.split()[2:]
        elif l == '}':
            stack.pop()
    vals = np.array([float(x) for x in motion.strip().splitlines()[2].split()])
    def euler_zxy(z, x, y):
        z, x, y = map(math.radians, (z, x, y))
        Rz = np.array([[math.cos(z),-math.sin(z),0],[math.sin(z),math.cos(z),0],[0,0,1]])
        Rx = np.array([[1,0,0],[0,math.cos(x),-math.sin(x)],[0,math.sin(x),math.cos(x)]])
        Ry = np.array([[math.cos(y),0,math.sin(y)],[0,1,0],[-math.sin(y),0,math.cos(y)]])
        return Rz @ Rx @ Ry
    order = []
    def walk(j):
        order.append(j)
        for c in joints[j]['children']: walk(c)
    walk(0)
    pos = [None]*len(joints); rot = [None]*len(joints)
    idx = 0; chan = {}
    for j in order:
        ch = joints[j].get('channels', [])
        chan[j] = dict(zip(ch, vals[idx:idx+len(ch)])); idx += len(ch)
    for j in order:
        d = chan[j]
        R = euler_zxy(d.get('Zrotation',0), d.get('Xrotation',0), d.get('Yrotation',0))
        off = joints[j]['offset'].copy()
        if 'Xposition' in d:
            off = np.array([d['Xposition'], d['Yposition'], d['Zposition']])
        p = joints[j]['parent']
        if p < 0:
            rot[j] = R; pos[j] = off
        else:
            rot[j] = rot[p] @ R
            pos[j] = pos[p] + rot[p] @ off
    return joints, np.array(pos)

def main(bvh_path, out_path):
    joints, pos = parse_bvh(bvh_path)
    by_name = {j['name']: i for i, j in enumerate(joints)}
    def P(name): return pos[by_name[name]]
    # facing from head -> eye midpoint; right = (fz, 0, -fx)
    head = P('joint_114')
    eye_mid = (P('joint_122') + P('joint_124')) / 2
    f = eye_mid - head; f[1] = 0; f = f / np.linalg.norm(f)
    right = np.array([f[2], 0, -f[0]])
    print('facing', np.round(f,3), 'right', np.round(right,3))
    def to_daz(p):
        return np.array([np.dot(p, right), p[1], np.dot(p, f)]) / 100.0  # metros, +X derecha, +Y arriba, +Z frente
    # MediaPipe landmarks (33). Izquierda/derecha segun analisis de la jerarquia MHR.
    lm = np.zeros((33, 3))
    nose = eye_mid + f * 4
    lm[0] = to_daz(nose)
    lm[2] = to_daz(P('joint_122'))   # ojo izquierdo
    lm[5] = to_daz(P('joint_124'))   # ojo derecho
    lm[1] = lm[3] = lm[2]; lm[4] = lm[6] = lm[5]
    lm[7] = to_daz(head - right * 8)  # oreja izquierda
    lm[8] = to_daz(head + right * 8)  # oreja derecha
    lm[9] = lm[10] = lm[0]
    lm[11] = to_daz(P('joint_039'))  # hombro izquierdo
    lm[12] = to_daz(P('joint_075'))  # hombro derecho
    lm[13] = to_daz(P('joint_040'))  # codo izquierdo
    lm[14] = to_daz(P('joint_076'))  # codo derecho
    lm[15] = to_daz(P('joint_041'))  # muneca izquierda
    lm[16] = to_daz(P('joint_077'))  # muneca derecha
    lm[17] = to_daz(P('joint_060'))  # menique izquierdo
    lm[18] = to_daz(P('joint_096'))  # menique derecho
    lm[19] = to_daz(P('joint_048'))  # indice izquierdo
    lm[20] = to_daz(P('joint_084'))  # indice derecho
    lm[21] = lm[15]; lm[22] = lm[16]
    lm[23] = to_daz(P('joint_018'))  # cadera izquierda
    lm[24] = to_daz(P('joint_002'))  # cadera derecha
    lm[25] = to_daz(P('joint_019'))  # rodilla izquierda
    lm[26] = to_daz(P('joint_003'))  # rodilla derecha
    lm[27] = to_daz(P('joint_020'))  # tobillo izquierdo
    lm[28] = to_daz(P('joint_004'))  # tobillo derecho
    lm[29] = to_daz(P('joint_022'))  # talon izquierdo
    lm[30] = to_daz(P('joint_006'))  # talon derecho
    lm[31] = to_daz(P('joint_024'))  # punta pie izquierdo
    lm[32] = to_daz(P('joint_008'))  # punta pie derecho
    # compute_pose espera convencion MediaPipe (niega todo internamente)
    res = compute_pose(-lm, np.ones(33))
    print('frame_check', res.frame_check)
    for w in res.warnings: print('WARN', w)
    for bone, ang in res.angles.items():
        print(bone, [round(a,1) for a in ang])
    write_duf(res.angles, out_path, author='Pepe (SAM 3D Body -> Daz)')
    print('escrito', out_path)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
