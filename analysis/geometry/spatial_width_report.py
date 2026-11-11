"""Write the experiment comparison from frozen per-fit scores and untouched selection rules."""
import json

from analysis.geometry.spatial_width_validation import OUT, OTHER


ROOT = OUT / "scoring"
ORDER = ("old", "new", "h25", "h40", "h60", "h10", "h125")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(x):
    return "—" if x is None else f"{x:.3f}"


def table(headers, rows):
    return ["| "+" | ".join(headers)+" |", "|"+ "|".join(["---"]*len(headers))+"|",
            *["| "+" | ".join(map(str, row))+" |" for row in rows], ""]


def main():
    data = {(p.parent.parent.name,p.parent.name):read(p) for p in ROOT.glob("*/*/score.json")}
    gates, legacy = read(ROOT/"gates.json"), read(ROOT/"gates_vs_old.json")
    held = sorted(t for t,c in data if c=="held")
    joint = [t for t in held if "_joint_" in t]
    def score(tag):
        return data[tag,"held"]
    qualified = [t for t in joint if gates.get(t+"/held",{}).get("passes")
                 and legacy.get(t+"/held",{}).get("passes")]
    # The ranking below is fixed before reading the new independent RGB confirmation sites.
    best = min(qualified,key=lambda t:(score(t)["focus"]["near_block52"]["mae_px"],t)) if qualified else None
    cross_old=[t for t in joint if legacy.get(t+"/held",{}).get("passes")]
    diagnostic=None if best else (min(cross_old,key=lambda t:(score(t)["focus"]["near_block52"]["mae_px"],t))
                                  if cross_old else "new_joint_high")
    selection=dict(candidate=best,diagnostic_if_no_winner=diagnostic,satisfied_both_gates=sorted(qualified),ranked_on="held near_block52.mae_px",
                   considered_joint_candidates=sorted(joint),unscored_conditions=[
                       str(p.parent.relative_to(OUT/"fits")) for p in (OUT/"fits").glob("*/*/model.json")
                       if (p.parent.parent.name,p.parent.name) not in data])
    (ROOT/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    report=["# 同一原图漆心上的场宽、匹配与近边权重对照","",
            f"已评分 **{len(data)}** 组 52 帧重估。每组保存了实际拟合缓存的逐项身份校验以及逐点、逐帧原始像素读数。",
            "胜出须同时满足相同匹配图内和相对于旧图固定 65.5 m 的两套检查；先看留出解。"
            "多组通过时，按四个 52 时段帧的等权绝对误差从低到高排序。",""]
    if best:
        report += [f"通过两套检查的联合解为 **{', '.join(qualified)}**。按冻结漆心排序的候选为 **{best}**。",""]
    else:
        report += [f"当前已完成的联合解尚无一组同时通过两套检查。额外冻结漆心只复核探索候选 **{diagnostic}** 与参考解。"
                   "探索候选优先在满足旧图检查者中按 52 时段等权绝对误差排序；若该集合也为空，采用空间图近边权重最高的一组作为近边优先的对照。",""]
    report += ["原始比较对旧图及空间图各拟合固定或共享场宽，并改变可置信近边样本的权重。"
               "其后的混合图比较保留旧匹配全部权重，对新增匹配残差依次施加 0.25、0.4、0.6 的系数；"
               "观察其余锚点代价后，再将新增匹配系数缩至 0.10 和 0.125。后两阶段的漆心已在第一阶段评分，"
               "不是新的独立样本。所有阶段沿用同一组入选条件。",""]
    report += ["三点和第四点均为 39934 的近侧边线读数。52 四帧先按各帧漆心求平均、再对帧等权；dy 为最近投影 y 减漆心 y。"
               "三个中圈弧段按段等权。左右禁区用每侧两帧的两条原图截线。全局列始终对原有 823 个锚点评分；"
               "旧匹配列始终对原有 7,429 个对应评估共同光心下的双向投影。所有误差单位为 px。",""]
    for cond,heading in (("held","独立留出"),("full","全部观测参与拟合")):
        records=[]
        for prefix in ORDER:
            for mode in ("fixed68","fixed65","fixed65_strong","joint_base","joint_moderate","joint_strong","joint_high"):
                key=prefix+"_"+mode
                if (key,cond) not in data:
                    continue
                s=data[key,cond]
                f=s["focus"]
                vals=[s["width_m"],f["target3"]["mae_px"],f["target_fresh"]["mae_px"],f["near_block52"]["mae_px"],
                      f["near_block52"]["dy_px"],f["near_eight"]["mae_px"],f["arc_three"]["mae_px"],
                      f["arc_by_frame"]["39934"]["mae_px"],f["box_left_primary"]["mae_px"],f["box_right_primary"]["mae_px"],
                      s["global_anchors"]["all"]["mae_px"],s["sift"]["original"]["mean_px"],s["sift"]["spatial_all"]["mean_px"]]
                records.append([key,*(number(x) for x in vals)])
        report += ["## "+heading,"",*table(["解","宽 m","三点","第四点","52 四帧","52 dy","八帧","中圈","39934 中圈",
                                            "左禁区","右禁区","全局","旧匹配","空间匹配"],records)]
    report += ["## 两套入选检查","",
               "每个失败列列出超出容许量的项目。block52 包含绝对误差、垂直偏差和逐帧改善数量三项。"
               "表中要求完整通过全部检查。",""]
    records=[]
    def failures(g):
        if g is None:
            return "待对照"
        return "通过" if g["passes"] else "、".join(k for k,v in g["checks"].items() if not v["passed"])
    for tag in sorted(joint,key=lambda t:(ORDER.index(t.split("_")[0]), t)):
        records.append([tag,failures(gates.get(tag+"/held")),failures(legacy.get(tag+"/held"))])
    report += table(["联合解","同图固定宽对照","旧图固定宽对照"],records)
    report += ["## 哪些改变带来差别","",
               "在固定宽度、原近边权重下更换匹配图；在同一图、同一强权重下放开场宽；在同一图、同一宽度模式下改变近边权重。"
               "下表是右端解减左端解的留出误差变化；各次比较均重新拟合相机。",""]
    changes=[("old_fixed65","new_fixed65"),("old_fixed65","old_fixed65_strong"),
             ("new_fixed65","new_fixed65_strong"),("old_fixed65_strong","old_joint_strong"),
             ("new_fixed65_strong","new_joint_strong"),("old_joint_base","old_joint_high"),("new_joint_base","new_joint_high")]
    for prefix in ORDER[2:]:
        changes += [("old_fixed65",prefix+"_fixed65"),(prefix+"_joint_base",prefix+"_joint_high")]
    records=[]
    for a,b in changes:
        if (a,"held") not in data or (b,"held") not in data:
            continue
        p,q=(data[k,"held"] for k in (a,b))
        vals=[q["focus"][k]["mae_px"]-p["focus"][k]["mae_px"] for k in ("target3","target_fresh","near_block52","arc_three")]
        vals.append(q["global_anchors"]["all"]["mae_px"]-p["global_anchors"]["all"]["mae_px"])
        records.append([a+" → "+b,*(number(v) for v in vals)])
    report += table(["重估比较","三点变化","第四点变化","52 四帧变化","中圈变化","全局锚点变化"],records)
    report += ["## 逐帧近边与匹配验证",""]
    focus_tags=list(dict.fromkeys(t for t in ("old_fixed68","old_fixed65","new_fixed65","new_joint_high","h40_joint_high",best,diagnostic) if t))
    for tag in focus_tags:
        if (tag,"held") not in data:
            continue
        s=score(tag)
        f=s["focus"]
        report += ["### "+tag,"",*table(["帧","独立漆心数","绝对误差","有符号 dy"],
            [[str(fid),f["near_by_frame"][str(fid)]["readings"],number(f["near_by_frame"][str(fid)]["mae_px"]),
              number(f["near_by_frame"][str(fid)]["dy_px"])] for fid in OTHER])]
        sf=s["sift"]
        report += table(["匹配集合","帧对","对应数","双向误差"],[
            [k,group["unique_pairs"],group["matches"],number(group["mean_px"])] for k,group in sf.items()])
    reserve_path=OUT/"reserve/scores.json"
    if reserve_path.exists():
        reserve=read(reserve_path)
        report += ["## 选型后新冻结的漆心","",
                   "新增位置使用原图双剖面漆心，和此前漆心、全局点及 SIFT 端点至少相隔 64 px。"
                   "这里分别报告完全留出的近侧边线和辅助检查的一个中圈位置、一个右禁区位置。",""]
        records=[]
        for tag,conditions in reserve["results"].items():
            measurements=conditions["held"]
            vals=[measurements[k]["error_px"] for k in ("39934","52k_near","arc_8442","right_box_14414")]
            vals.append(measurements["52k_near"]["dy_px"])
            records.append([tag,*(number(v) for v in vals)])
        report += table(["留出解","39934","52 四帧","08442 中圈","14414 右禁区","52 dy"],records)
        report += ["[新位置原始剖面](../reserve/raw_transects.jpg) · [逐点分数](../reserve/per_site_errors.csv)",""]
    report += ["## 适用范围","",
               "旧图和空间图的 52xxx 整段近边均未用于对应留出解，四帧严格漆心只有七个，共享同一时段。"
               "另外四帧的漆心来自独立原图剖面，但所在边线仍可参与拟合。823 个锚中十个被上述时段和局部邻域真正移出训练。"
               "空间图的 114 个匹配也移出训练，仍可能和同帧对上其他匹配相关。三个弧段只覆盖三帧。"
               "这些结果只支持对这批镜头的内部比较。选择数据不能同时当作全新样本的最终验证。","",
               "[固定评价协议](protocol.md) · [逐模型总表](summary.csv) · [同图阈值原始结果](gates.json) · [旧图阈值原始结果](gates_vs_old.json)"]
    (ROOT/"results.md").write_text("\n".join(report)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
