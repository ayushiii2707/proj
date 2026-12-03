"""Render side-by-side clips from saved rollout frames (results/**/frames/*.npz)."""
import sys, os, numpy as np, cv2, imageio

def panel(frames, t, title, ok, primary, fire_step=None):
    f = frames[min(t, len(frames) - 1)].copy(); h, w = f.shape[:2]
    bar = np.full((44, w, 3), 245, np.uint8)
    col = (0, 120, 0) if ok else (190, 0, 0); done = t >= len(frames) - 1
    cv2.putText(bar, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(bar, (("SUCCESS" if ok else f"FAIL: {primary}") if done else "running"), (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col if done else (90, 90, 90), 1, cv2.LINE_AA)
    if fire_step is not None and fire_step <= t < fire_step + 10:
        cv2.putText(f, "cube displaced 7 cm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 140, 0), 2, cv2.LINE_AA)
    return np.concatenate([bar, f], 0)

def make(out, items, fire_step=None, fps=10):
    """items: list of (title, npz path). Frames are held on the last frame until the longest clip ends."""
    data = [(t, np.load(p)) for t, p in items]; n = max(len(z["frames"]) for _, z in data)
    ims = [np.concatenate([panel(z["frames"], t, title, bool(z["success"]), str(z["primary"]), fire_step) for title, z in data], 1) for t in range(n)]
    os.makedirs(os.path.dirname(out), exist_ok=True); imageio.mimsave(out, ims, fps=fps, macro_block_size=1); print("wrote", out, f"{len(ims)} frames")

if __name__ == "__main__":
    d = "results/worldmodel/frames"
    for L, name in (("T003", "recovery_T003_mixed"), ("T011", "recovery_T011_failure")):
        make(f"results/worldmodel/clips/{name}.mp4", [("VLA alone", f"{d}/vla_{L}.npz"), ("VLA + world model (8 cand.)", f"{d}/wm_real_{L}.npz"), ("VLA + shuffled-action WM", f"{d}/wm_shuffled_{L}.npz")], fire_step=12)
