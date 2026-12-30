import numpy as np

C = 299792458.


def rotation(yaw):
    a = np.deg2rad(yaw)
    return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])


def los_score(rays, method):
    if not len(rays.gain):
        return None
    w = abs(rays.gain)**2
    if not w.sum():
        return None
    w /= w.sum()
    t = rays.params[:,0]*1e9
    if method == 'first-power':
        return w[t.argmin()]
    return np.sqrt(w @ (t-w@t)**2)


def locate(rays, tx, yaw, height, side=1):
    if not len(rays.params):
        return None
    tau, u = rays.params[rays.params[:,0].argmin()]
    d = C*tau
    y, z = d*u, height-tx[2]
    x2 = d*d-y*y-z*z
    if x2 < 0:
        return None
    return (tx + rotation(yaw) @ [side*np.sqrt(x2),y,z])[:2]


def reflect(rays, tx, rx, yaw, method, delay_tol_ns, direction_tol):
    rot = rotation(yaw)
    q = rot.T @ (rx-tx)
    distance = np.linalg.norm(q)
    if method == 'geometry-2d' and abs(q[2]) > 1e-4:
        raise ValueError('geometry-2d requires equal TX/RX heights')
    points, invalid = [], 0
    for tau,u in rays.params:
        d = tau*C
        if abs(d-distance) <= delay_tol_ns*1e-9*C and abs(u-q[1]/distance) <= direction_tol:
            continue
        z = q[2]/max(d,1e-15)
        if d <= distance or u*u+z*z > 1:
            invalid += 1
            continue
        v = np.array([np.sqrt(1-u*u-z*z),u,z])
        t = (d*d-distance**2)/(2*(d-v@q))
        points.append(tx + rot @ (t*v))
    return np.array(points).reshape(-1,3), invalid


def local_xy(tx, yaw, xy):
    return rotation(yaw)[:2,:2].T @ (np.asarray(xy)-tx[:2])


def global_xy(tx, yaw, xy):
    return rotation(yaw)[:2,:2] @ xy + tx[:2]


def restore_xy(tx, yaw, prediction, target, side=None):
    if target == 'global' and side is None:
        return prediction
    local = prediction.copy() if target == 'local' else local_xy(tx,yaw,prediction)
    if side is not None:
        local[0] = side*abs(local[0])
    return global_xy(tx,yaw,local)
