import argparse
import sys

import cv2
import numpy as np


def segment_potato(img):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mx, my = int(w * 0.05), int(h * 0.05)
    rect = (mx, my, w - 2 * mx, h - 2 * my)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    potato = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    cnts, _ = cv2.findContours(potato, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    biggest = max(cnts, key=cv2.contourArea)
    clean = np.zeros_like(potato)
    cv2.drawContours(clean, [biggest], -1, 255, thickness=cv2.FILLED)
    return clean


def clean_mask(m, min_area):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    for c in cnts:
        if cv2.contourArea(c) >= min_area:
            cv2.drawContours(out, [c], -1, 255, thickness=cv2.FILLED)
    return out


def detect_defects(img, potato_mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    inner = cv2.erode(potato_mask, k)
    area = int(cv2.countNonZero(inner))
    if area == 0:
        return None

    med_v = float(np.median(V[inner > 0]))
    med_s = float(np.median(S[inner > 0]))
    min_area = max(30, int(area * 0.001))

    dark = ((V < med_v * 0.55) | (V < 60)) & (inner > 0)
    dark = clean_mask(dark.astype(np.uint8) * 255, min_area)

    green = ((H >= 35) & (H <= 85) & (S > 40) & (V > 40)) & (inner > 0)
    green = clean_mask(green.astype(np.uint8) * 255, min_area)

    mold = ((S < max(35, med_s * 0.4)) & (V > med_v * 1.15) & (V > 140)) & (inner > 0)
    mold = clean_mask(mold.astype(np.uint8) * 255, min_area)

    green = cv2.bitwise_and(green, cv2.bitwise_not(dark))
    mold = cv2.bitwise_and(mold, cv2.bitwise_not(dark | green))
    total = cv2.bitwise_or(cv2.bitwise_or(dark, green), mold)

    def pct(m):
        return 100.0 * cv2.countNonZero(m) / area

    return {
        "dark": dark,
        "green": green,
        "mold": mold,
        "total": total,
        "dark_pct": pct(dark),
        "green_pct": pct(green),
        "mold_pct": pct(mold),
        "total_pct": pct(total),
    }


def grade(res):
    t = res["total_pct"]
    if res["mold_pct"] > 3 or t > 30:
        return "SEVERE / ROTTEN", "Heavily damaged, discard it", (0, 0, 255)
    if t > 10:
        return "MODERATE", "Moderate damage, cut away the damaged part generously or discard if soft", (0, 128, 255)
    if t > 2:
        return "LIGHT", "Light damage, cut away the affected part and use the rest", (0, 255, 255)
    return "HEALTHY", "Looks healthy", (0, 200, 0)


def draw(img, res, label, color):
    out = img.copy()
    overlay = out.copy()
    overlay[res["dark"] > 0] = (0, 0, 255)
    overlay[res["green"] > 0] = (0, 200, 0)
    overlay[res["mold"] > 0] = (255, 128, 0)
    out = cv2.addWeighted(overlay, 0.5, out, 0.5, 0)

    for key, c in (("dark", (0, 0, 255)), ("green", (0, 200, 0)), ("mold", (255, 128, 0))):
        cnts, _ = cv2.findContours(res[key], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, c, 2)

    lines = [
        f"Grade: {label}",
        f"Dark spots: {res['dark_pct']:.1f}%",
        f"Mold (white/gray): {res['mold_pct']:.1f}%",
        f"Green: {res['green_pct']:.1f}%",
        f"Total damage: {res['total_pct']:.1f}%",
    ]
    y = 28
    for i, line in enumerate(lines):
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    color if i == 0 else (255, 255, 255), 2)
        y += 28
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="result.jpg")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit("Could not read the image. Check the path.")

    scale = 900 / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    potato = segment_potato(img)
    if potato is None:
        sys.exit("Could not find a potato in the image.")

    res = detect_defects(img, potato)
    if res is None:
        sys.exit("Potato area is too small.")

    label, advice, color = grade(res)
    out = draw(img, res, label, color)
    cv2.imwrite(args.out, out)

    print(f"Dark spots     : {res['dark_pct']:.1f}%")
    print(f"Mold (white/gray): {res['mold_pct']:.1f}%")
    print(f"Green          : {res['green_pct']:.1f}%")
    print(f"Total damage   : {res['total_pct']:.1f}%")
    print(f"Grade          : {label} -> {advice}")
    print(f"Saved image to : {args.out}")

    if args.show:
        cv2.imshow("Potato", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
