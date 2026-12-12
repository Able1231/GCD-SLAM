import math
import torch
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def inverse_sigmoid(x):
    return torch.log(x / (1 - x))


def to_numpy(x):
    return x.detach().cpu().numpy()


def psnr(image, gt):
    mse = ((image - gt) ** 2).reshape(image.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def RGB2SH(rgb):
    # rgb: [N, 3] in [0, 1]
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))


def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def depth2points(uv, depth, f, centre):
    # uv: [N, 2] pixel coords (x, y)
    # depth: [N, 1]
    # f: scalar focal length
    # centre: [2] = (cx, cy)
    xy = (uv - centre) * depth / f  # [N, 2]
    return torch.cat([xy, depth], dim=-1)  # [N, 3] in camera frame


def get_dog_norm(img, kernel):
    # img: [C, H, W]
    # kernel: [1, 1, k, k] disc/averaging kernel
    C = img.shape[0]
    kernel = kernel.repeat(C, 1, 1, 1)  # [C, 1, k, k]
    img_blur = F.conv2d(img[None], kernel, padding="same", groups=C)[0]  # [C, H, W]
    dog = (img - img_blur).abs()  # [C, H, W]
    dog = dog.mean(0) if C > 1 else dog[0]  # [H, W]
    return dog / (dog.max() + 1e-8)


def sample(tensor, uv, width, height):
    # tensor: [1, 1, H, W]
    # uv: [1, 1, N, 2] in pixel coords (x, y)
    # returns [1, 1, 1, N] so that sample(...)[0, 0, 0] is the [N] sampled values
    uv = uv.clone()
    uv[..., 0] = 2.0 * uv[..., 0] / (width - 1) - 1.0
    uv[..., 1] = 2.0 * uv[..., 1] / (height - 1) - 1.0
    B, C, H, W = tensor.shape
    grid = uv.squeeze(1).unsqueeze(2)  # [B, N, 1, 2]
    out = F.grid_sample(tensor, grid, align_corners=True)  # [B, C, N, 1]
    return out.permute(0, 1, 3, 2)  # [B, C, 1, N]


def make_torch_sampler(focal, H, W):
    # Placeholder for compatibility; not used in the static mapping path.
    return None


def sixD2mtx(r):
    # r: [3, 2] first two columns of a rotation matrix
    b1 = F.normalize(r[:, 0:1], dim=0)  # [3, 1]
    b2 = F.normalize(r[:, 1:2] - torch.sum(b1 * r[:, 1:2], dim=0) * b1, dim=0)  # [3, 1]
    b3 = torch.cross(b1[:, 0], b2[:, 0], dim=0)[:, None]  # [3, 1]
    return torch.cat([b1, b2, b3], dim=1)  # [3, 3]


# ---------------------------------------------------------------------------
# Rotation / quaternion helpers (used for loop closure; kept for completeness)
# ---------------------------------------------------------------------------
def mtx2unitquat(R):
    # R: [3, 3] -> unit quaternion (w, x, y, z)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = torch.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = torch.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = torch.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = torch.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    return torch.stack([w, x, y, z])


def unitquat2mtx(q):
    # q: [4] (w, x, y, z) -> [3, 3]
    w, x, y, z = q[0], q[1], q[2], q[3]
    return torch.stack([
        torch.stack([1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w]),
        torch.stack([2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w]),
        torch.stack([2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y]),
    ])


def quat_mul(q1, q2):
    # q1, q2: [..., 4] (w, x, y, z)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack([w, x, y, z], dim=-1)


def rotation_distance(R1, R2):
    # R1, R2: [N, 3, 3]
    R_rel = R1.transpose(1, 2) @ R2
    trace = torch.diagonal(R_rel, dim1=-2, dim2=-1).sum(-1)
    cos_angle = (trace - 1) / 2
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
    return torch.acos(cos_angle)


def align_poses(Rts, gt_Rts):
    # Sim(3) (Umeyama) alignment of Rts onto gt_Rts using translation centroids.
    # Rts, gt_Rts: [N, 4, 4]
    src = Rts[:, :3, 3].cpu().numpy().astype(np.float64)
    dst = gt_Rts[:, :3, 3].cpu().numpy().astype(np.float64)

    src_mean = src.mean(0)
    dst_mean = dst.mean(0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    H = src_c.T @ dst_c
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    scale = (S.sum() / (src_c ** 2).sum()) if (src_c ** 2).sum() > 0 else 1.0
    t = dst_mean - scale * (R @ src_mean)

    T = torch.eye(4, device=Rts.device)
    T[:3, :3] = torch.from_numpy((scale * R).astype(np.float32))
    T[:3, 3] = torch.from_numpy(t.astype(np.float32))
    return T
