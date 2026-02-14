# -*- coding: utf-8 -*-
"""
圆角方形管9工况路径生成器（修正版-圆角单向偏移）
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass


# ============== 配置参数 ==============
@dataclass
class Config:
    """程序配置参数"""
    side: float = 100.0
    radius: float = 10.0
    num_layers: int = 120
    num_divisions: int = 100
    base_z: float = 0.0
    layer_height: float = 1.0
    user_frame: int = 2
    user_tool: int = 1
    wait_time: float = 5.0
    wait_short: float = 0.5
    laser_no: int = 1600
    feed_params: str = "1,2.8"
    linear_speed: str = "10mm/sec CNT100"
    arc_speed_cnt: str = "10mm/sec CNT100"
    linear_speed_fine: str = "10mm/sec FINE"


# ============== 几何函数（关键修改）==============
def build_aux_points_by_side_with_offset(side: float, r: float, offset: float = 0.0) -> np.ndarray:
    """
    生成圆角方形的8个交点，支持单向外偏移
    坐标系定义：
    - 顶边（右侧，x=h）：向 +x 方向偏移
    - 底边（左侧，x=0）：向 -x 方向偏移
    - 左边（上侧，y>0）：向 +y 方向偏移
    - 右边（下侧，y<0）：向 -y 方向偏移

    关键：圆角半径保持 r 不变，只调整直线位置和圆心位置
    """
    h = side
    # 四条直线的位置（单向偏移后）
    x_top = h + offset  # 顶边向 +x 偏移
    x_bottom = -offset  # 底边向 -x 偏移
    y_left = h / 2 + offset  # 左边向 +y 偏移
    y_right = -(h / 2 + offset)  # 右边向 -y 偏移

    # 8个交点（圆弧与直线的交点）
    # 顺时针顺序：从左上角开始
    return np.array([
        [x_top, y_left - r],  # P0: 顶边起点（与左上圆角的交点）
        [x_top, y_right + r],  # P1: 顶边终点（与右上圆角的交点）
        [x_top - r, y_right],  # P2: 右边起点（与右上圆角的交点）
        [x_bottom + r, y_right],  # P3: 右边终点（与右下圆角的交点）
        [x_bottom, y_right + r],  # P4: 底边起点（与右下圆角的交点）
        [x_bottom, y_left - r],  # P5: 底边终点（与左下圆角的交点）
        [x_bottom + r, y_left],  # P6: 左边起点（与左下圆角的交点）
        [x_top - r, y_left],  # P7: 左边终点（与左上圆角的交点）
        ], dtype = float)

def circle_center_r_from_corner(pts8: np.ndarray, r: float) -> Tuple[np.ndarray, float]:
    """
    根据8个交点恢复4个圆角圆心

    关键：圆心位置根据交点反推，确保圆弧半径始终为 r
    """
    P = np.asarray(pts8, float).reshape(8, 2)

    # 右上角圆心（在 P1 和 P2 之间）
    C1 = np.array([P[1, 0] - r, P[2, 1] + r], dtype=float)

    # 右下角圆心（在 P3 和 P4 之间）
    C2 = np.array([P[3, 0] + r, P[3, 1] + r], dtype=float)

    # 左下角圆心（在 P5 和 P6 之间）
    C3 = np.array([P[5, 0] + r, P[6, 1] - r], dtype=float)

    # 左上角圆心（在 P7 和 P0 之间）
    C4 = np.array([P[7, 0] + r, P[7, 1] - r], dtype=float)

    return np.vstack([C1, C2, C3, C4]), float(r)


def arc_mid_points_pi_over_4(pts8: np.ndarray, r: float) -> np.ndarray:
    """
    计算四个圆角的 π/4 中点

    基于实际圆心和半径 r 计算
    """
    C, actual_r = circle_center_r_from_corner(pts8, r)
    s = actual_r / np.sqrt(2.0)
    
    # 四个圆角的 45° 中点
    A1m = C[0] + np.array([+s, -s])  # 右上圆角（圆心向右下45°）
    A2m = C[1] + np.array([-s, -s])  # 右下圆角（圆心向左下45°）
    A3m = C[2] + np.array([-s, +s])  # 左下圆角（圆心向左上45°）
    A4m = C[3] + np.array([+s, +s])  # 左上圆角（圆心向右上45°）

    return np.vstack([A1m, A2m, A3m, A4m])


def _outward_normal_for_seg(seg_id: int) -> np.ndarray:
    """
    四条直线段的外法线
    seg0:(0,1) 顶边 → +x
    seg1:(2,3) 右边 → -y
    seg2:(4,5) 底边 → -x
    seg3:(6,7) 左边 → +y
    """
    normals = np.array([[+1.0, 0.0],  # seg 0
                        [0.0, -1.0],  # seg 1
                        [-1.0, 0.0],  # seg 2
                        [0.0, +1.0]])  # seg 3
    return normals[seg_id]


def offset_S_only(S: np.ndarray, pts8: np.ndarray, r: float, delta: float, tol: float = 1e-6) -> np.ndarray:
    """
    只对偏移点 S 做外偏
    """
    seg_id = which_line_segment_for_S(pts8, S)
    if seg_id >= 0:
        n = _outward_normal_for_seg(seg_id)
        return S + delta * n

    # 兜底：按圆角径向外扩
    C, _ = circle_center_r_from_corner(pts8, r)
    k = int(np.argmin([np.linalg.norm(S - c) for c in C]))
    v = S - C[k]
    nv = np.linalg.norm(v)
    if nv < tol:
        return S.copy()
    scale = (r + delta) / r
    return C[k] + v * scale


def make_S_param_plan(pts8: np.ndarray, N_div: int):
    """生成 (seg_id, t) 的参数化计划"""
    P = np.asarray(pts8, float).reshape(8, 2)
    segs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    lens = [np.linalg.norm(P[j] - P[i]) for (i, j) in segs]
    Ltot = sum(lens)
    base = [int(np.floor(N_div * L / Ltot)) for L in lens]
    used = sum(base)
    order = np.argsort(lens)[::-1]
    idx = 0
    while used < N_div:
        base[order[idx % 4]] += 1
        used += 1
        idx += 1
    plan = []
    for seg_id, count in enumerate(base):
        if count <= 0:
            continue
        ts = np.linspace(0.0, 1.0, count + 2, endpoint=True)[1:-1]
        for t in ts:
            plan.append((seg_id, float(t)))
    return plan


def S_from_param(pts8: np.ndarray, seg_id: int, t: float) -> np.ndarray:
    """用 (seg_id, t) 在当前几何上做线性插值得到坐标"""
    P = np.asarray(pts8, float).reshape(8, 2)
    segs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    i, j = segs[seg_id]
    return (1.0 - t) * P[i] + t * P[j]


def build_path_forward(pts8: np.ndarray, r: float) -> Tuple[np.ndarray, List[str]]:
    """构建正向路径（顺时针）"""
    P = np.asarray(pts8, float).reshape(8, 2)
    A1m, A2m, A3m, A4m = arc_mid_points_pi_over_4(pts8, r)

    pts = np.array([
        P[0], P[1],
        P[1], A1m, P[2],
        P[3],
        P[3], A2m, P[4],
        P[5],
        P[5], A3m, P[6],
        P[7],
        P[7], A4m, P[0]
    ], dtype=float)

    cmds = ['L', 'A', 'A', 'A', 'L', 'A', 'A', 'A', 'L', 'A', 'A', 'A', 'L', 'A', 'A', 'A']
    assert len(pts) == 17 and len(cmds) == 16
    return pts, cmds


def build_path_reverse(pts8: np.ndarray, r: float) -> Tuple[np.ndarray, List[str]]:
    """构建反向路径（逆时针）"""
    P = np.asarray(pts8, float).reshape(8, 2)
    A1m, A2m, A3m, A4m = arc_mid_points_pi_over_4(pts8, r)

    pts = np.array([
        P[1], P[0],
        P[0], A4m, P[7],
        P[6],
        P[6], A3m, P[5],
        P[4],
        P[4], A2m, P[3],
        P[2],
        P[2], A1m, P[1]
    ], dtype=float)

    cmds = ['L', 'A', 'A', 'A', 'L', 'A', 'A', 'A', 'L', 'A', 'A', 'A', 'L', 'A', 'A', 'A']
    assert len(pts) == 17 and len(cmds) == 16
    return pts, cmds


def subdivide_points_on_lines_only(pts8: np.ndarray, N_div: int) -> np.ndarray:
    """在四条直线段上生成均匀分布的偏移点"""
    P = np.asarray(pts8, float).reshape(8, 2)
    segs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    lens = [np.linalg.norm(P[j] - P[i]) for (i, j) in segs]
    Ltot = sum(lens)
    base = [int(np.floor(N_div * L / Ltot)) for L in lens]
    used = sum(base)
    order = np.argsort(lens)[::-1]
    idx = 0
    while used < N_div:
        base[order[idx % 4]] += 1
        used += 1
        idx += 1

    pts_list = []
    for count, (i, j) in zip(base, segs):
        if count <= 0:
            continue
        for t in np.linspace(0.0, 1.0, count + 2, endpoint=True)[1:-1]:
            pts_list.append((1.0 - t) * P[i] + t * P[j])

    return np.array(pts_list, float)


def point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray, tol=1e-6) -> bool:
    """判断p是否在线段ab上（排除端点）"""
    if np.allclose(p, a, atol=tol) or np.allclose(p, b, atol=tol):
        return False
    ap = p - a
    ab = b - a
    if abs(np.cross(ab, ap)) > tol * max(1.0, np.linalg.norm(ab)):
        return False
    return True


def which_line_segment_for_S(pts8: np.ndarray, S: np.ndarray) -> int:
    """返回S属于哪条直线：0顶, 1右, 2底, 3左；否则-1"""
    P = np.asarray(pts8, float).reshape(8, 2)
    lines = [(0, 1), (2, 3), (4, 5), (6, 7)]
    for k, (i, j) in enumerate(lines):
        if point_on_segment(S, P[i], P[j]):
            return k
    return -1


def inject_S_into_base_line_forward(pts: np.ndarray, cmds: List[str], pts8: np.ndarray,
                                    S: Optional[np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    """在直线段中注入偏移点S（正向路径）"""
    if S is None:
        return pts.copy(), cmds.copy()

    seg_id = which_line_segment_for_S(pts8, S)
    if seg_id < 0:
        return pts.copy(), cmds.copy()

    line_end_indices = [1, 5, 9, 13]
    line_L_indices = [0, 4, 8, 12]
    end_pts = [pts8[1], pts8[3], pts8[5], pts8[7]]

    target_idx = line_end_indices[seg_id]
    L_cmd_idx = line_L_indices[seg_id]

    if np.linalg.norm(pts[target_idx] - end_pts[seg_id]) > 1e-6:
        return pts.copy(), cmds.copy()

    assert cmds[L_cmd_idx] == 'L'

    pts_new = pts.tolist()
    cmds_new = cmds.copy()
    pts_new.insert(target_idx, S.tolist())
    cmds_new.insert(L_cmd_idx + 1, 'L')

    return np.array(pts_new, float), cmds_new


def inject_S_into_base_line_reverse(pts: np.ndarray, cmds: List[str], pts8: np.ndarray,
                                    S: Optional[np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    """在直线段中注入偏移点S（反向路径）"""
    if S is None:
        return pts.copy(), cmds.copy()

    seg_id = which_line_segment_for_S(pts8, S)
    if seg_id < 0:
        return pts.copy(), cmds.copy()

    line_end_indices = [1, 13, 9, 5]
    line_L_indices = [0, 12, 8, 4]
    end_pts = [pts8[0], pts8[2], pts8[4], pts8[6]]

    target_idx = line_end_indices[seg_id]
    L_cmd_idx = line_L_indices[seg_id]

    if np.linalg.norm(pts[target_idx] - end_pts[seg_id]) > 1e-6:
        return pts.copy(), cmds.copy()

    assert cmds[L_cmd_idx] == 'L'

    pts_new = pts.tolist()
    cmds_new = cmds.copy()
    pts_new.insert(target_idx, S.tolist())
    cmds_new.insert(L_cmd_idx + 1, 'L')

    return np.array(pts_new, float), cmds_new


def find_S_index_in_path(pts: np.ndarray, S: np.ndarray, tol=1e-6) -> int:
    """在路径点中找到S的索引"""
    for i, pt in enumerate(pts):
        if np.linalg.norm(pt - S) < tol:
            return i
    return 0


# ============== 单轨迹调度器 ==============
@dataclass
class SingleTrackScheduler:
    side: float
    radius: float
    config: Config
    start_idx: int = 0
    step: int = 0
    direction_pattern: Tuple[str, ...] = ('+',)
    shared_S_plan: Optional[List[Tuple[int, float]]] = None
    offset: float = 0.0

    def build(self) -> Tuple[List[np.ndarray], List[List[str]], List[int], List[str]]:
        pts8 = build_aux_points_by_side_with_offset(self.side, self.radius, self.offset)

        if self.shared_S_plan is not None:
            S_candidates = np.array([S_from_param(pts8, seg_id, t)
                                     for (seg_id, t) in self.shared_S_plan], float)
        else:
            S_candidates = subdivide_points_on_lines_only(pts8, self.config.num_divisions)

        layers_pts, layers_cmds, layers_sidx, layers_directions = [], [], [], []
        for L in range(self.config.num_layers):
            direction = self.direction_pattern[L % len(self.direction_pattern)]
            layers_directions.append(direction)

            if direction == '+':
                base_pts, base_cmds = build_path_forward(pts8, self.radius)
                inject_func = inject_S_into_base_line_forward
            else:
                base_pts, base_cmds = build_path_reverse(pts8, self.radius)
                inject_func = inject_S_into_base_line_reverse

            S = None
            if len(S_candidates) > 0:
                current_S_idx = (self.start_idx + L * self.step) % len(S_candidates)
                S = S_candidates[current_S_idx]

            ptsL, cmdsL = inject_func(base_pts, base_cmds, pts8, S)
            s_idx = find_S_index_in_path(ptsL, S) if S is not None else 0
            layers_pts.append(ptsL)
            layers_cmds.append(cmdsL)
            layers_sidx.append(s_idx)

        return layers_pts, layers_cmds, layers_sidx, layers_directions


# ============== 双轨迹构建器 ==============
def build_dual_by_offset(side: float, radius: float, delta: float, config: Config,
                         start_idx: int, step: int,
                         direction_pattern: Tuple[str, ...]) -> Tuple[
    List[np.ndarray], List[List[str]], List[int], List[str]]:
    plan = make_S_param_plan(build_aux_points_by_side_with_offset(side, radius, 0.0),
                             config.num_divisions)

    inner_scheduler = SingleTrackScheduler(
        side, radius, config, start_idx, step, direction_pattern,
        shared_S_plan=plan,
        offset=0.0
    )
    inner_pts, inner_cmds, inner_sidx, inner_dirs = inner_scheduler.build()

    outer_scheduler = SingleTrackScheduler(
        side, radius, config, start_idx, step, direction_pattern,
        shared_S_plan=plan,
        offset=delta
    )
    outer_pts, outer_cmds, outer_sidx, outer_dirs = outer_scheduler.build()

    pts8_inner = build_aux_points_by_side_with_offset(side, radius, 0.0)
    for i in range(config.num_layers):
        S_in = inner_pts[i][inner_sidx[i]]
        S_out = offset_S_only(S_in, pts8_inner, radius, delta)
        outer_pts[i][outer_sidx[i]] = S_out

    dual_pts, dual_cmds, dual_sidx, dual_dirs = [], [], [], []
    for i in range(config.num_layers):
        dual_pts.extend([inner_pts[i], outer_pts[i]])
        dual_cmds.extend([inner_cmds[i], outer_cmds[i]])
        dual_sidx.extend([inner_sidx[i], outer_sidx[i]])
        dual_dirs.extend([inner_dirs[i], outer_dirs[i]])
    return dual_pts, dual_cmds, dual_sidx, dual_dirs


# ============== LS程序生成器 ==============
@dataclass
class LSProgramBuilder:
    config: Config

    def _header(self, prog_name: str, category: str) -> str:
        return f"""/PROG  {prog_name}
/ATTR
OWNER\t\t= MNEDITOR;
COMMENT\t\t= "{category}";
PROG_SIZE\t= 1727;
CREATE\t\t= DATE 25-09-08  TIME 09:40:16;
MODIFIED\t= DATE 25-09-08  TIME 09:40:16;
FILE_NAME\t= {prog_name};
VERSION\t\t= 0;
LINE_COUNT\t= 23;
MEMORY_SIZE\t= 2055;
PROTECT\t\t= READ_WRITE;
TCD:\tSTACK_SIZE\t= 0,
\tTASK_PRIORITY\t= 50,
\tTIME_SLICE\t= 0,
\tBUSY_LAMP_OFF\t= 0,
\tABORT_REQUEST\t= 0,
\tPAUSE_REQUEST\t= 0;
DEFAULT_GROUP\t= 1,*,*,*,*;
CONTROL_CODE\t= 00000000 00000000;
/APPL
\tARC Welding Equipment : 1,*,*,*,*;
/MN
"""

    def _p1_block(self, x: float, y: float, z: float) -> str:
        return f"""P[1]{{
   GP1:
\tUF : {self.config.user_frame}, UT : {self.config.user_tool},\t\tCONFIG : 'N U T, 0, 0, 0',
\tX =   {x:8.3f}  mm,  \tY =  {y:8.3f}  mm,  \tZ =   {z:8.3f}  mm,
\tW =   -.000 deg,     \tP =      .000 deg,  \tR =   -.000 deg
}};
"""

    def _p2000_block(self, x: float, y: float, z: float) -> str:
        return f"""P[2000]{{
   GP1:
\tUF : {self.config.user_frame}, UT : {self.config.user_tool},\t\tCONFIG : 'N U T, 0, 0, 0',
\tX =   {x:8.3f}  mm,  \tY =  {y:8.3f}  mm,\tZ = {z:8.3f}  mm,
\tW =   -.000 deg,     \tP =   .000 deg,   \tR =   -.000 deg
}};
"""

    def _fmt_pos_cart(self, idx: int, x: float, y: float, z: float) -> str:
        return f"""P[{idx}]{{
   GP1:
\tUF : {self.config.user_frame}, UT : {self.config.user_tool},\t\tCONFIG : 'N U T, 0, 0, 0',
\tX = {x:8.3f}  mm,\tY = {y:8.3f}  mm,\tZ = {z:8.3f}  mm,
\tW =   -.000 deg,\tP =      .000 deg,\tR =   -.000 deg
}};
"""
    def _Event_sequence(self,idx:int,x:float,y:float,z:float):
         return x,y,z;



    def build_ls_text(self, prog_name: str, category: str,
                      layers_pts: List[np.ndarray], layers_cmds: List[List[str]],
                      layers_sidx: List[int], rows_per_layer: int = 1) -> str:
        """生成LS程序文本"""
        mn_lines = []
        ln = 1
        mn_lines.append(self._header(prog_name, category))
        mn_lines.append(f"   {ln}:  OVERRIDE=100% ;\n");ln += 1
        mn_lines.append(f"   {ln}:  UFRAME_NUM={self.config.user_frame} ;\n");ln += 1
        mn_lines.append(f"   {ln}:  UTOOL_NUM={self.config.user_tool} ;\n");ln += 1
        mn_lines.append(f"   {ln}:  TIMER[1]=RESET ;\n");ln += 1
        mn_lines.append(f"   {ln}:  TIMER[1]=START ;\n");ln += 1
        mn_lines.append(f"   {ln}:  L P[1] {self.config.linear_speed_fine};\n");ln += 1
        mn_lines.append(f"   {ln}:  CALL OPEN_GAS;\n");ln += 1
        mn_lines.append(f"   {ln}:  CALL FEED_ON({self.config.feed_params});\n");ln += 1
        mn_lines.append(f"   {ln}:  WAIT  {self.config.wait_time}(sec);\n");ln += 1
        pos_lines = [self._p1_block(layers_pts[0][0][0], layers_pts[0][0][1], 0)]
        p_idx = 2
        layers_ids = []
        data=[]
        for r, pts in enumerate(layers_pts):
            layer_idx = r // rows_per_layer
            z = self.config.base_z + layer_idx * self.config.layer_height

            ids = []
            for pt in pts:
                pos_lines.append(self._fmt_pos_cart(p_idx, pt[0], pt[1], z))
                data.append(self._Event_sequence(p_idx, pt[0], pt[1], z))

                ids.append(p_idx)
                p_idx += 1
            layers_ids.append(ids)
        df = pd.DataFrame(data)
        df.to_excel(f"{category}.xlsx", index=False)
        for li, (ids, s_idx, cmds) in enumerate(zip(layers_ids, layers_sidx, layers_cmds)):
            M = len(ids)

            if li == 0:
                mn_lines.append(f"   {ln}:  L P[{ids[0]}] {self.config.linear_speed};\n");
                ln += 1

            mn_lines.append(f"   {ln}:  L P[{ids[s_idx]}] {self.config.linear_speed_fine};\n");
            ln += 1
            for i in range(s_idx, M - 1):
                nxt = i + 1
                c = cmds[i]
                prefix = 'L' if c == 'L' else 'A'
                spd = self.config.linear_speed if c == 'L' else self.config.arc_speed_cnt
                mn_lines.append(f"   {ln}:  CALL LASER_ON({self.config.laser_no});\n");
                ln += 1
                mn_lines.append(f"   {ln}:  {prefix} P[{ids[nxt]}] {spd};\n");
                ln += 1

            for i in range(0, s_idx):
                nxt = i + 1
                c = cmds[i]
                prefix = 'L' if c == 'L' else 'A'
                spd = self.config.linear_speed if c == 'L' else self.config.arc_speed_cnt
                mn_lines.append(f"   {ln}:  {prefix} P[{ids[nxt]}] {spd};\n");
                ln += 1

            mn_lines.append(f"   {ln}:  CALL LASER_OFF;\n");
            ln += 1
        mn_lines.append(f"   {ln}:  CALL CLOSE_GAS;\n");ln += 1
        mn_lines.append(f"   {ln}:  CALL FEED_OFF({self.config.feed_params});\n");ln += 1
        mn_lines.append(f"   {ln}:  L P[2000] {self.config.linear_speed_fine};\n");ln += 1
        mn_lines.append(f"   {ln}:  TIMER[1]=STOP ;\n");ln += 1

        final_layer = (len(layers_pts) - 1) // rows_per_layer
        final_z = self.config.base_z + final_layer * self.config.layer_height
        pos_lines.append(self._p2000_block(layers_pts[-1][-1][0], layers_pts[-1][-1][1], final_z))

        return "".join(mn_lines) + "\n/POS\n" + "".join(pos_lines) + "/END\n"

    def save_ls(self, prog_name: str, category: str,
                layers_pts: List[np.ndarray], layers_cmds: List[List[str]],
                layers_sidx: List[int], out_path: str, rows_per_layer: int = 1):
        """保存LS程序文件"""
        content = self.build_ls_text(prog_name, category, layers_pts, layers_cmds,
                                     layers_sidx, rows_per_layer)
        Path(out_path).write_text(content, encoding="utf-8")
        print(f"  ✓ LS程序已保存: {out_path}")


# ============== Excel导出 ==============
def export_to_excel(layers_pts: List[np.ndarray], filename: str, rows_per_layer: int = 1):
    """导出坐标到Excel"""
    records = []
    for i, pts in enumerate(layers_pts):
        physical_layer = i // rows_per_layer + 1
        track = 'inner' if rows_per_layer == 2 and i % 2 == 0 else (
            'outer' if rows_per_layer == 2 else 'single')

        n = len(pts)
        if n >= 5:
            indices = [0, n // 4, n // 2, 3 * n // 4, -1]
        else:
            indices = list(range(n)) + [-1]
        key_pts = pts[indices]

        record = {
            'layer': physical_layer,
            'track': track,
            'x_0': key_pts[0][0], 'y_0': key_pts[0][1],
            'x_90': key_pts[1][0] if len(key_pts) > 1 else key_pts[0][0],
            'y_90': key_pts[1][1] if len(key_pts) > 1 else key_pts[0][1],
            'x_180': key_pts[2][0] if len(key_pts) > 2 else key_pts[0][0],
            'y_180': key_pts[2][1] if len(key_pts) > 2 else key_pts[0][1],
            'x_270': key_pts[3][0] if len(key_pts) > 3 else key_pts[0][0],
            'y_270': key_pts[3][1] if len(key_pts) > 3 else key_pts[0][1],
            'x_360': key_pts[-1][0], 'y_360': key_pts[-1][1]
        }
        records.append(record)

    df = pd.DataFrame(records)
    df.to_excel(filename, index=False)
    print(f"  ✓ Excel已保存: {filename}")


# ============== 主程序 ==============
def main():
    """主程序：生成9个工况"""
    config = Config(
        side=100.0,
        radius=10.0,
        num_layers=30,
        num_divisions=100,
        layer_height=1.0
    )

    step_map = {'step0': 0, 'step1': 2, 'step3': 4}
    forward = ('+',)
    alternating = ('+', '-')

    categories = [
        ("单道_正向_step0", dict(step=step_map['step0'], direction=forward, delta=None)),
        ("单道_正向_step1", dict(step=step_map['step1'], direction=forward, delta=None)),
        ("单道_正向_step3", dict(step=step_map['step3'], direction=forward, delta=None)),
        ("单道_交替_step0", dict(step=step_map['step0'], direction=alternating, delta=None)),
        ("单道_交替_step1", dict(step=step_map['step1'], direction=alternating, delta=None)),
        ("单道_交替_step3", dict(step=step_map['step3'], direction=alternating, delta=None)),
        ("同层双道_交替_step0", dict(step=step_map['step0'], direction=alternating, delta=1.5)),
        ("同层双道_交替_step1", dict(step=step_map['step1'], direction=alternating, delta=1.5)),
        ("同层双道_交替_step3", dict(step=step_map['step3'], direction=alternating, delta=1.5)),
    ]

    builder = LSProgramBuilder(config)
    print("=" * 70)
    print(" " * 20 + "圆角方形管9工况路径生成器（修正版）")
    print("=" * 70)
    print(f"配置参数:")
    print(f"  - 方形边长: {config.side} mm")
    print(f"  - 圆角半径: {config.radius} mm")
    print(f"  - 总层数: {config.num_layers}")
    print(f"  - 层高: {config.layer_height} mm")
    print(f"  - Z范围: {config.base_z} 到 {config.base_z + (config.num_layers - 1) * config.layer_height} mm")
    print("=" * 70)

    for idx, (name, cfg) in enumerate(categories, 1):
        print(f"\n[工况 {idx}/9] {name}")
        print(f"  参数: step={cfg['step']}, direction={cfg['direction']}, delta={cfg.get('delta', 'N/A')}")

        try:
            if cfg['delta'] is None:
                scheduler = SingleTrackScheduler(
                    side=config.side,
                    radius=config.radius,
                    config=config,
                    start_idx=0,
                    step=cfg['step'],
                    direction_pattern=cfg['direction'],
                    offset=0.0
                )
                layers_pts, layers_cmds, layers_sidx, layers_dirs = scheduler.build()
                rows_per_layer = 1
            else:
                layers_pts, layers_cmds, layers_sidx, layers_dirs = build_dual_by_offset(
                    side=config.side,
                    radius=config.radius,
                    delta=cfg['delta'],
                    config=config,
                    start_idx=0,
                    step=cfg['step'],
                    direction_pattern=cfg['direction']
                )
                rows_per_layer = 2

            print(f"  生成路径: {len(layers_pts)}行")
            print(f"  方向分布: +正向={layers_dirs.count('+')}层, -反向={layers_dirs.count('-')}层")
            print(f"  平均点数: {np.mean([len(pts) for pts in layers_pts]):.1f}点/层")

            excel_file = f"坐标数据-方形管-{name}.xlsx"
            export_to_excel(layers_pts, excel_file, rows_per_layer)

            ls_file = f"FANGXING_{name}.LS"
            builder.save_ls("untitled", name, layers_pts, layers_cmds,
                            layers_sidx, ls_file, rows_per_layer)
            print(f"  状态: ✓ 完成")

        except Exception as e:
            print(f"  状态: ✗ 错误 - {str(e)}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"✓ 所有9个工况处理完成！")
    print(f"  生成文件清单:")
    print(f"    - Excel坐标文件: 9个")
    print(f"    - LS机器人程序: 9个")
    print(f"  文件命名规则:")
    print(f"    - Excel: 坐标数据-方形管-<工况名>.xlsx")
    print(f"    - LS程序: FANGXING_<工况名>.LS")
    print("=" * 70)
if __name__ == "__main__":
    main()