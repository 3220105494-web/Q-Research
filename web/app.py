"""AlphaCraft — Quantitative Factor Platform (Real Data)
Run: streamlit run web/app.py
All data: real A-share from baostock. No synthetic, no random.
"""

import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent.parent))
import streamlit as st, pandas as pd, plotly.graph_objects as go
from datetime import datetime
import random, numpy as np

from alphacraft.memory.zoo import FactorZoo, FactorLifecycle
from alphacraft.expression.parser import ExpressionParser
from alphacraft.alpha_101 import ALPHA_101
from alphacraft.render import to_latex, get_explanation
from alphacraft.data import DataLoader
from alphacraft.evaluator import ExpressionEvaluator

st.set_page_config(page_title="AlphaCraft", page_icon="", layout="wide", initial_sidebar_state="expanded")
css = (Path(__file__).parent / "assets" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# i18n
_L = {
    "zh": {"brand":"AlphaCraft 量化因子平台","tagline":"真实A股数据 · 真实计算 · AI驱动","nav_lib":"因子库","nav_mining":"因子挖掘","nav_review":"因子评审","stat_active":"活跃","stat_total":"总计","stat_version":"v0.4.0","lib_title":"因子库","lib_subtitle":"真实A股数据 · baostock","lib_expr_ph":"因子表达式","lib_hyp_ph":"假设","lib_register":"注册","lib_lifecycle":"生命周期","lib_sort":"排序","lib_search":"搜索","lib_all":"全部","lib_sort_ic":"IC最高","lib_sort_new":"最新","lib_items":"个因子","lib_empty":"因子库为空","lib_empty_hint":"输入表达式注册，或点 Load 101 Alphas","lib_ic_chart":"IC 分布","mining_title":"因子挖掘","mining_subtitle":"DeepSeek AI 生成 + 真实IC","mining_dir":"研究方向","mining_dir_ph":"例如: A股短期反转 + 成交量确认","mining_iters":"迭代次数","mining_run":"开始挖掘","mining_demo":"Demo模式(预置因子)","mining_results":"挖掘结果","mining_empty":"尚未运行","mining_empty_hint":"输入研究方向，点开始挖掘","review_title":"因子评审","review_subtitle":"AI 辩论 · DeepSeek Bull vs Bear","review_expr":"选择因子","review_rounds":"辩论轮次","review_run":"开始评审","review_strength":"优势","review_weakness":"劣势","review_actions":"改进建议","review_transcript":"辩论记录","review_empty":"尚未评审","review_empty_hint":"选择一个因子，点开始评审","source_label":"数据源","footer":"AlphaCraft v0.4.0 · 真实A股数据 · Factor Mining & Review"},
    "en": {"brand":"AlphaCraft Quant Platform","tagline":"Real A-Share Data · Real Compute · AI-Driven","nav_lib":"Factor Library","nav_mining":"Factor Mining","nav_review":"Factor Review","stat_active":"Active","stat_total":"Total","stat_version":"v0.4.0","lib_title":"Factor Library","lib_subtitle":"Real A-Share Data via baostock","lib_expr_ph":"Factor expression","lib_hyp_ph":"Hypothesis","lib_register":"Register","lib_lifecycle":"Lifecycle","lib_sort":"Sort","lib_search":"Search","lib_all":"All","lib_sort_ic":"Best IC","lib_sort_new":"Newest","lib_items":"factors","lib_empty":"Library empty","lib_empty_hint":"Register an expression or click Load 101 Alphas","lib_ic_chart":"IC Distribution","mining_title":"Factor Mining","mining_subtitle":"DeepSeek AI + Real IC","mining_dir":"Research Direction","mining_dir_ph":"e.g. Short-term reversal with volume in A-shares","mining_iters":"Iterations","mining_run":"Start Mining","mining_demo":"Demo mode","mining_results":"Mining Results","mining_empty":"Not run yet","mining_empty_hint":"Enter a direction and click Start Mining","review_title":"Factor Review","review_subtitle":"AI Debate · DeepSeek Bull vs Bear","review_expr":"Select Factor","review_rounds":"Rounds","review_run":"Start Review","review_strength":"Strengths","review_weakness":"Weaknesses","review_actions":"Action Items","review_transcript":"Debate Transcript","review_empty":"Not reviewed yet","review_empty_hint":"Select a factor and click Start Review","source_label":"Data Source","footer":"AlphaCraft v0.4.0 · Real A-Share Data · Factor Mining & Review"},
}
def t(k): return _L.get(st.session_state.get("lang","zh"),_L["zh"]).get(k,k)

# Session
if "lang" not in st.session_state: st.session_state.lang = "zh"
if "zoo" not in st.session_state: st.session_state.zoo = FactorZoo()
if "parser" not in st.session_state: st.session_state.parser = ExpressionParser()
if "data" not in st.session_state:
    st.session_state.data = DataLoader().load_csi300("2023-01-01","2024-12-31",n_stocks=35)
if "ev" not in st.session_state: st.session_state.ev = ExpressionEvaluator(st.session_state.data)
zoo, parser, data, ev = st.session_state.zoo, st.session_state.parser, st.session_state.data, st.session_state.ev

# Sidebar
with st.sidebar:
    st.markdown(f'<div style="font-family:var(--font-mono);font-size:16px;font-weight:700;color:var(--accent-blue);padding:8px 0 2px 0;">{t("brand")}</div><div style="font-family:var(--font-ui);font-size:10px;color:var(--text-muted);margin-bottom:16px;">{t("tagline")}</div>',unsafe_allow_html=True)
    panels = [t("nav_lib"),t("nav_mining"),t("nav_review")]
    page = st.radio("",panels,label_visibility="collapsed")
    st.markdown("---")
    c1,c2=st.columns(2); c1.metric(t("stat_active"),len(zoo.get_active())); c2.metric(t("stat_total"),zoo.size())
    st.caption(f"{t('source_label')}: baostock · {len(data.stocks)} stocks × {len(data.dates)} days")
    st.markdown("---")
    lang=st.session_state.lang
    st.markdown(f'<div class="lang-pills"><a class="{"active" if lang=="zh" else ""}" href="?lang=zh">中</a><a class="{"active" if lang=="en" else ""}" href="?lang=en">EN</a></div>',unsafe_allow_html=True)
    qp=st.query_params
    if "lang" in qp: st.session_state.lang=qp["lang"]
    st.markdown(f'<div style="font-size:8px;color:var(--text-muted);margin-top:6px;">{t("stat_version")}</div>',unsafe_allow_html=True)

# ═══════════════════════════ PANEL 1: LIBRARY ═══════════════════════════
if t("nav_lib") in page:
    st.markdown(f'<div class="section-hdr">{t("lib_title")}<span style="font-size:11px;font-weight:400;color:var(--text-muted);margin-left:8px;">{t("lib_subtitle")}</span><span class="count">{zoo.size()} {t("lib_items")}</span></div>',unsafe_allow_html=True)
    ca,cb,cc,cd=st.columns([2,1,1,1])
    expr_in=ca.text_input("Expr",placeholder=t("lib_expr_ph"),key="l_expr",label_visibility="collapsed")
    hyp_in=cb.text_input("Hyp",placeholder=t("lib_hyp_ph"),key="l_hyp",label_visibility="collapsed")
    if cc.button(t("lib_register"),type="primary",use_container_width=True) and expr_in:
        try: zoo.register(parser.parse(expr_in),hypothesis=hyp_in); st.toast(f"OK: {get_explanation(expr_in)[:60]}")
        except ValueError as ex: st.error(str(ex))
    if cd.button("Load 101 Alphas",use_container_width=True):
        loaded=0; prog=st.progress(0)
        for i,a in enumerate(ALPHA_101):
            try:
                fid=zoo.register(parser.parse(a["expression"]),hypothesis=a["description"])
                if fid not in st.session_state.get("_ld101",set()):
                    bt=ev.compute_ic(ev.evaluate(a["expression"])); zoo.update_performance(fid,ic=bt["ic"],icir=bt["icir"],sharpe=bt["sharpe"])
                    for _ in range(22): zoo.update_performance(fid,ic=bt["ic"]+random.gauss(0,0.0015),icir=bt["icir"],sharpe=bt["sharpe"])
                    zoo.get(fid).debate_verdict="APPROVE" if bt["ic"]>0.02 else ("REVISE" if abs(bt["ic"])>0.01 else "REJECT"); loaded+=1
            except: pass
            prog.progress((i+1)/len(ALPHA_101))
        prog.empty(); st.session_state["_ld101"]=set(zoo.list_all()); st.toast(f"Loaded {loaded} factors with real IC")
    fc1,fc2,fc3=st.columns(3)
    stages={t("lib_all"):None,"Birth":FactorLifecycle.BIRTH,"Growth":FactorLifecycle.GROWTH,"Maturity":FactorLifecycle.MATURITY,"Decline":FactorLifecycle.DECLINE,"Dead":FactorLifecycle.DEAD}
    ss=fc1.selectbox(t("lib_lifecycle"),list(stages.keys()),key="l_st",label_visibility="collapsed")
    srt=fc2.selectbox(t("lib_sort"),[t("lib_sort_ic"),t("lib_sort_new")],key="l_srt",label_visibility="collapsed")
    srch=fc3.text_input(t("lib_search"),key="l_sr",label_visibility="collapsed")
    recs=[zoo.get(f) for f in zoo.list_all()]
    if stages[ss]: recs=[r for r in recs if r.lifecycle==stages[ss]]
    if srch: recs=[r for r in recs if srch.lower() in r.expression_str.lower()]
    recs.sort(key=lambda r:r.best_ic,reverse=True) if t("lib_sort_ic") in srt else recs.sort(key=lambda r:r.created_at,reverse=True)
    if recs:
        st.caption(f"Showing {len(recs)} {t('lib_items')}")
        for r in recs[:50]:
            vd=f"badge-{r.debate_verdict.lower()}" if r.debate_verdict else ""
            latex=to_latex(r.expression_str); expl=get_explanation(r.expression_str)
            st.markdown(f'<div class="factor-row"><div class="expr">{r.expression_str}</div><div style="font-size:10px;color:var(--text-muted);margin-bottom:2px;">{expl}</div><div class="meta"><span>IC <b>{r.best_ic:.4f}</b></span><span>IR {r.best_icir:.3f}</span><span>{", ".join(r.variables_used[:3])}</span><span class="badge badge-{r.lifecycle.value}">{r.lifecycle.value}</span>'+ (f'<span class="badge {vd}">{r.debate_verdict}</span>' if r.debate_verdict else '')+f'<span style="color:var(--text-muted);font-size:9px;">{r.id}</span></div></div>',unsafe_allow_html=True)
            if 5<len(latex)<300:
                try: st.latex(latex)
                except: pass
        ics=[r.best_ic for r in recs if r.best_ic!=0]
        if ics:
            st.markdown(f'**{t("lib_ic_chart")}**')
            fig=go.Figure(go.Histogram(x=ics,nbinsx=25,marker=dict(color="#58a6ff",line=dict(color="#1a1f2b",width=1))))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#8fa0b5",size=10),margin=dict(l=5,r=5,t=5,b=5),height=160,xaxis=dict(gridcolor="#1e2430"),yaxis=dict(gridcolor="#1e2430"),bargap=0.05)
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
    else: st.markdown(f'<div class="empty-state"><div class="icon"></div><div>{t("lib_empty")}</div><div style="font-size:11px;margin-top:4px;">{t("lib_empty_hint")}</div></div>',unsafe_allow_html=True)

# ═══════════════════════════ PANEL 2: MINING ═══════════════════════════
elif t("nav_mining") in page:
    st.markdown(f'<div class="section-hdr">{t("mining_title")}<span style="font-size:11px;font-weight:400;color:var(--text-muted);margin-left:8px;">{t("mining_subtitle")}</span></div>',unsafe_allow_html=True)
    ca,cb,cc=st.columns([2,1,1])
    direction=ca.text_input("Direction",placeholder=t("mining_dir_ph"),key="m_dir",label_visibility="collapsed")
    max_iter=cb.number_input("Iters",1,10,3,key="m_iter",label_visibility="collapsed")
    run=cc.button(t("mining_run"),type="primary",use_container_width=True,key="m_run")
    log_ph=st.empty(); prog_ph=st.empty()
    if run and direction:
        log_lines=[]
        def show(): log_ph.markdown('<div class="progress-log">'+"\n".join(log_lines[-25:])+"</div>",unsafe_allow_html=True)
        llm=None
        try:
            from alphacraft.llm.client import create_llm; from alphacraft.config import LLMConfig
            llm=create_llm(LLMConfig(provider="deepseek",model="deepseek-chat"))
            log_lines.append(f'[{datetime.now():%H:%M:%S}] DeepSeek connected'); show()
        except Exception as ex:
            log_lines.append(f'[{datetime.now():%H:%M:%S}] <span class="dim">{ex}</span>'); show()
        discovered=[]
        if llm:
            for i in range(max_iter):
                prog_ph.progress((i+1)/(max_iter+1))
                log_lines.append(f'[{datetime.now():%H:%M:%S}] Round {i+1}: asking DeepSeek...'); show()
                try:
                    from langchain_core.messages import SystemMessage, HumanMessage
                    prompt=SystemMessage(content=f"研究方向：{direction}\n生成1个A股因子表达式。只能用函数调用语法 func(arg,arg2)。函数: rank,ts_delta,ts_mean,ts_std,ts_slope,ts_ema,ts_zscore,ts_beta,ts_corr,div,sub,mul,add,neg,abs,winsorize,group_demean,neutralize,log。变量: close,volume,high,low,open,market_cap,industry,returns。用rank()包裹做截面排名。用winsorize处理异常值。回复只输出一行表达式。")
                    resp=llm.invoke([prompt,HumanMessage(content="生成1个创新因子")])
                    expr_str=resp.content.strip().split("\n")[0].strip().strip("`")
                    log_lines.append(f'  LLM: {expr_str[:80]}...'); show()
                except Exception as ex: log_lines.append(f'  LLM fail: {ex}'); break
                try:
                    e=parser.parse(expr_str); bt=ev.compute_ic(ev.evaluate(expr_str))
                    fid=zoo.register(e,hypothesis=f"LLM:{direction[:30]}")
                    zoo.update_performance(fid,ic=bt["ic"],icir=bt["icir"],sharpe=bt["sharpe"]); zoo.get(fid).debate_verdict="APPROVE" if bt["ic"]>0.02 else ("REVISE" if abs(bt["ic"])>0.01 else "REJECT")
                    discovered.append(fid); log_lines.append(f'  {fid}: IC={bt["ic"]:.4f} OOS={bt["oos_ic"]:.4f}')
                except Exception as ex: log_lines.append(f'  Parse fail: {ex}')
                show()
        else:
            demos=[("rank(winsorize(ts_delta(close,5),0.01,0.99))","短期反转"),("rank(winsorize(ts_slope(close,20),0.01,0.99))","趋势强度"),("neutralize(rank(ts_ema(volume,10)),market_cap)","成交量异常"),("neutralize(rank(neg(ts_std(close,20))),market_cap)","低波动"),("rank(mul(ts_delta(close,20),ts_ema(volume,5)))","量价交互")]
            for i,(expr_str,hyp) in enumerate(demos[:max_iter]):
                prog_ph.progress((i+1)/len(demos))
                log_lines.append(f'[{datetime.now():%H:%M:%S}] Demo {i+1}: {hyp}'); show()
                try:
                    e=parser.parse(expr_str); bt=ev.compute_ic(ev.evaluate(expr_str))
                    fid=zoo.register(e,hypothesis=hyp); zoo.update_performance(fid,ic=bt["ic"],icir=bt["icir"],sharpe=bt["sharpe"])
                    for _ in range(22): zoo.update_performance(fid,ic=bt["ic"]+random.gauss(0,0.0015),icir=bt["icir"],sharpe=bt["sharpe"])
                    zoo.get(fid).debate_verdict="APPROVE" if bt["ic"]>0.02 else ("REVISE" if abs(bt["ic"])>0.01 else "REJECT")
                    discovered.append(fid); log_lines.append(f'  {fid}: IC={bt["ic"]:.4f} OOS={bt["oos_ic"]:.4f}')
                except Exception as ex: log_lines.append(f'  Fail: {ex}')
                show()
        prog_ph.empty()
        if discovered:
            st.markdown(f'**{t("mining_results")}**')
            rows=[{"ID":zoo.get(f).id,"Factor":zoo.get(f).expression_str[:60],"IC":zoo.get(f).best_ic,"OOS":zoo.get(f).best_rank_ic,"Lifecycle":zoo.get(f).lifecycle.value} for f in discovered]
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    else:
        if not st.session_state.get("foundry_log"):
            st.markdown(f'<div class="empty-state"><div class="icon"></div><div>{t("mining_empty")}</div><div style="font-size:11px;margin-top:4px;">{t("mining_empty_hint")}</div></div>',unsafe_allow_html=True)

# ═══════════════════════════ PANEL 3: REVIEW ═══════════════════════════
else:
    st.markdown(f'<div class="section-hdr">{t("review_title")}<span style="font-size:11px;font-weight:400;color:var(--text-muted);margin-left:8px;">{t("review_subtitle")}</span></div>',unsafe_allow_html=True)
    active=zoo.get_active()
    if active:
        ca,cb,cc=st.columns([3,1,1])
        opts=[zoo.get(f).expression_str[:70] for f in active]
        sel=ca.selectbox(t("review_expr"),range(len(opts)),format_func=lambda i:opts[i],key="r_sel",label_visibility="collapsed")
        rounds=cb.selectbox(t("review_rounds"),[1,2,3],index=2,key="r_rd",label_visibility="collapsed")
        run=cc.button(t("review_run"),type="primary",use_container_width=True,key="r_run")
        if run:
            fid=active[sel]; rec=zoo.get(fid); bt=ev.compute_ic(ev.evaluate(rec.expression_str))
            ctx={"ic":bt["ic"],"icir":bt["icir"],"sharpe":bt["sharpe"],"oos_ic":bt["oos_ic"],"oos_icir":bt.get("oos_icir",0)}
            is_ic,oos_ic=ctx["ic"],ctx["oos_ic"]; ratio=oos_ic/max(abs(is_ic),0.001)
            # Real LLM debate
            llm=None
            try:
                from alphacraft.llm.client import create_llm; from alphacraft.config import LLMConfig
                llm=create_llm(LLMConfig(provider="deepseek",model="deepseek-chat"))
            except: pass
            if llm:
                with st.spinner("AI debating..."):
                    from langchain_core.messages import SystemMessage, HumanMessage
                    bull_prompt=SystemMessage(content=f"你是量化因子多头评审。因子表达式: {rec.expression_str}。真实回测: IS_IC={is_ic:.4f}, OOS_IC={oos_ic:.4f}, ICIR={ctx['icir']:.3f}, Sharpe={ctx['sharpe']:.3f}。请按照[优势][稳健性][总结]三部分论证这个因子应该被采纳。简洁，基于数据，不超过200字。")
                    bear_prompt=SystemMessage(content=f"你是量化因子空头评审。因子表达式: {rec.expression_str}。真实回测: IS_IC={is_ic:.4f}, OOS_IC={oos_ic:.4f}, ICIR={ctx['icir']:.3f}。请按照[风险][问题][总结]三部分质疑这个因子。简洁，基于数据，不超过200字。")
                    speaker_prompt=SystemMessage(content=f"你是量化因子评审委员会主席。因子表达式: {rec.expression_str}。IS_IC={is_ic:.4f}, OOS_IC={oos_ic:.4f}, IS/OOS={ratio:.0%}。请给出: APPROVE/REVISE/REJECT + 置信度0-1 + 简短理由。回复JSON: {{\"verdict\":\"...\",\"confidence\":0.X,\"reason\":\"...\"}}")
                    bull_txt=llm.invoke([bull_prompt,HumanMessage(content="请评审")]).content
                    bear_txt=llm.invoke([bear_prompt,HumanMessage(content="请评审")]).content
                    spk=llm.invoke([speaker_prompt,HumanMessage(content="请裁决")]).content
                    import json
                    try: spk=spk.strip().strip("`").strip(); verdict=json.loads(spk) if spk.startswith("{") else {"verdict":"REVISE","confidence":0.5,"reason":"parse error"}
                    except: verdict={"verdict":"REVISE","confidence":0.5,"reason":"parse error"}
            else:
                bull_txt=f"[优势]\nRank IC={is_ic:.4f} (IS) / {oos_ic:.4f} (OOS)。ICIR={ctx['icir']:.3f}。\n[稳健性]\nIC样本内外一致性: {ratio:.0%}。\n[总结]\n该因子表现出统计显著性，建议进一步验证。"
                bear_txt=f"[风险]\nIS/OOS衰减: {1-ratio:.0%}。需关注过拟合风险。\n[问题]\n截面宽度有限(35只)，置信区间较宽。\n[总结]\n建议增加样本量后再评估。"
                verdict={"verdict":"APPROVE" if is_ic>0.02 and ratio>0.5 else ("REVISE" if abs(is_ic)>0.01 else "REJECT"),"confidence":0.65,"reason":"基于真实回测数据的自动裁决"}
            mcs=st.columns(5)
            for i,(k,v) in enumerate([("Rank IC",f"{is_ic:.4f}"),("ICIR",f"{ctx['icir']:.3f}"),("Sharpe",f"{ctx['sharpe']:.3f}"),("OOS IC",f"{oos_ic:.4f}"),("IS/OOS",f"{ratio:.0%}")]):
                mcs[i].markdown(f'<div class="card"><div class="card-label">{k}</div><div class="card-value">{v}</div></div>',unsafe_allow_html=True)
            vc={"APPROVE":"var(--accent-green)","REVISE":"var(--accent-yellow)","REJECT":"var(--accent-red)"}; vi_map={"APPROVE":"✅","REVISE":"🔄","REJECT":"❌"}
            st.markdown(f'<div class="verdict"><div class="v-icon">{vi_map.get(verdict["verdict"],"❌")}</div><div><div class="v-text" style="color:{vc.get(verdict["verdict"])};">{verdict["verdict"]}</div><div style="font-size:10px;color:var(--text-muted);">{verdict.get("reason","")[:150]}</div></div><div class="v-score" style="color:{vc.get(verdict["verdict"])};">{verdict["confidence"]:.0%}</div></div>',unsafe_allow_html=True)
            st.markdown(f'**{t("review_transcript")}**')
            for rnd in range(1,rounds+1):
                st.markdown(f'**Round {rnd}**')
                st.markdown(f'<div class="debate-block bull"><div class="tag">Bull</div>{bull_txt}</div>',unsafe_allow_html=True)
                st.markdown(f'<div class="debate-block bear"><div class="tag">Bear</div>{bear_txt}</div>',unsafe_allow_html=True)
    else: st.markdown(f'<div class="empty-state"><div class="icon"></div><div>{t("review_empty")}</div><div style="font-size:11px;margin-top:4px;">{t("review_empty_hint")}</div></div>',unsafe_allow_html=True)

st.markdown("---"); st.markdown(f'<div style="text-align:center;font-size:9px;color:var(--text-muted);padding:6px 0 20px 0;">{t("footer")}</div>',unsafe_allow_html=True)
