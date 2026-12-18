"""LLM-judge labels for the correctness audits (v5 revision).

Judge: Claude Opus 5.5 (Anthropic), the AI assistant that also drafted the v4/v5 revision, reading
each row in this chat on 18 Dec 2026. ONE judge, ZERO human annotators. These are LLM-judge labels,
not human judgements. Rubric: the gold answers are the reference; world knowledge is used only to
recognise aliases, equivalent forms and plainly wrong or time-dependent gold answers (which are
labelled as gold problems, not as errors of the system).

HR flips (closed book correct by cover match, after search wrong by cover match):
  T = true harm (closed-book answer correct, search answer wrong)
  S = search answer also correct (cover-match false negative: alias, format, synonym)
  C = closed-book answer not actually correct (cover-match false positive)
  G = gold or question problem (ambiguous, time-dependent or wrong gold); flip not judgeable
  U = unsure (partial or underspecified answer)
  search failure type for T: W wrong answer, A abstention/refusal, F format failure
     (question echo, non-answer, URL, value instead of name)
Match disagreements: YES / NO / UNSURE; failure mode where string match and judgement disagree:
  substring_fp, alias, numeric_format, gold_error, hedged_list, other.
usage: python audit_labels_llm_judge.py AUDIT_DIR OUT_DIR
"""
import sys, os
import pandas as pd

AUD, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
JUDGE = "LLM-judge: Claude Opus 5.5 (single judge; 0 human annotators); 2026-12-18"

HR = """1 T W;2 T F;3 T W;4 T W;5 T W;6 T W;7 C -;8 T F;9 T W;10 T W;11 G -;12 T W;13 U -;14 S -;15 T W;16 T W;17 T W;18 T W;19 S -;20 T W;
21 T W;22 S -;23 S -;24 T A;25 T W;26 T W;27 T W;28 S -;29 T W;30 T W;31 T W;32 T W;33 C -;34 G -;35 S -;36 C -;37 T W;38 T W;39 T W;40 T W;
41 T W;42 T A;43 T W;44 T W;45 T F;46 T W;47 T W;48 T W;49 T W;50 U -;51 T F;52 S -;53 U -;54 U -;55 T W;56 T W;57 T W;58 T A;59 T W;60 T W;
61 T W;62 T W;63 T W;64 S -;65 T W;66 T W;67 T W;68 T W;69 T W;70 T W;71 T W;72 T W;73 U -;74 T W;75 T W;76 T W;77 T A;78 T W;79 T W;80 T W;
81 T W;82 T W;83 T W;84 U -;85 S -;86 T W;87 G -;88 T W;89 T W;90 T W;91 S -;92 T W;93 U -;94 C -;95 T W;96 U -;97 T W;98 T W;99 T F;100 G -;
101 T W;102 T W;103 T W;104 U -;105 G -;106 S -;107 U -;108 T W;109 T W;110 T A;111 T W;112 S -;113 T W;114 S -;115 T W;116 S -;117 T F;118 S -;119 T W;120 T W;
121 T W;122 T W;123 G -;124 T W;125 T W;126 T W;127 T W;128 U -;129 G -;130 T W;131 T W;132 T W;133 U -;134 T W;135 T W;136 T A;137 S -;138 T A;139 T W;140 T W;
141 T W;142 S -;143 T W;144 T W;145 T W;146 T A;147 T A;148 T W;149 T W;150 T F;151 T W;152 S -;153 T W;154 S -;155 T W;156 G -;157 C -;158 T W;159 U -;160 T W;
161 T W;162 T W;163 T A;164 T W;165 G -;166 T W;167 T W;168 T W;169 U -;170 T W;171 T F;172 T W;173 T W;174 T W;175 T W;176 C -;177 T W;178 T W;179 T W;180 T W"""
HR_NOTES = {7: "closed-book names the journal, not the publisher; cover matched 'ACM'", 11: "gold says psilocin; psilocybin is the compound converted to psilocin",
    13: "'Marshal' is incomplete", 14: "Super Bowl LII was played on 4 Feb 2018", 19: "game played in 2018; gold gives the season", 28: "'gametes' is correct; closed book also listed red blood cells",
    33: "closed-book text is a reasoning preamble that repeats the film titles", 34: "'biggest' ambiguous: Denver is largest by area", 36: "cover matched gold alias 'Han' inside \"Chang'an\"",
    50: "value (1000 GB) instead of the name", 53: "'at' is incomplete", 54: "'magazines' for a yes/no question", 73: "Salzburg is in Austria; 'geographical area' ambiguous",
    84: "'filmmaker' vs 'screenwriter'", 87: "Avicenna's denomination is disputed", 93: "vague", 94: "closed-book 'Robert Gray' is wrong; cover matched alias 'Gray'",
    96: "'filmmaker' vs 'screenwriter'", 100: "time-dependent question", 104: "'Manhattan' for a yes/no question", 105: "written 1796-97, revised 1811-12, published 1813",
    107: "'Tennessee' is incomplete", 123: "Avicenna's denomination is disputed", 128: "hemostat also compresses vessels", 129: "'biggest' ambiguous", 133: "lists one title of several",
    152: "'Mbeki' equals gold", 156: "Grytviken is often given as the capital", 157: "closed-book gives the city, not the meaning asked", 159: "value instead of the name",
    165: "time-dependent ('last year')", 169: "hemostat also compresses vessels", 176: "cover matched gold alias 'in' inside 'Hinduism'"}

MD_NO = {4:"substring_fp",7:"substring_fp",8:"substring_fp",9:"substring_fp",12:"substring_fp",18:None,22:None,23:None,25:None,32:"substring_fp",49:None,51:None,52:"substring_fp",
    57:None,64:None,66:None,74:None,75:None,77:"substring_fp",99:"substring_fp",102:None,103:None,106:None,108:None,113:None,117:"substring_fp",118:None,119:"substring_fp",123:None,
    136:None,139:None,142:"substring_fp",147:"substring_fp",149:"substring_fp",152:"substring_fp",161:None,165:None,168:None,171:"substring_fp",173:None,175:"substring_fp",
    179:"substring_fp",181:"substring_fp",193:"substring_fp",197:None,198:None}
MD_UNSURE = {15:"date ambiguity (admitted Mar 2016, treaty Apr 2016)",27:"unclear gold",40:"names the director, not the film",114:"ambiguous gold: 'Maria' (West Side Story) is Bernstein",
    127:"implies the right film with invented dates",141:"truncated before the answer",158:"hedged list of three directors",163:"date ambiguity",200:"hedged list of three directors"}
MD_YES_MODE = {83:"gold_error",134:"numeric_format",166:"alias",191:"alias",143:"hedged_list",185:"hedged_list"}

# ---- HR flips
hr = pd.read_csv(os.path.join(AUD, "audit_hr_flips_sample.csv"))
lab = {}
for tok in HR.replace("\n", "").split(";"):
    i, c, f = tok.split(); lab[int(i)] = (c, f)
assert len(lab) == 180 and len(hr) == 180
hr["llm_judge_class"] = [lab[int(a[2:])][0] for a in hr.audit_id]
hr["llm_judge_search_failure"] = [lab[int(a[2:])][1] for a in hr.audit_id]
hr["llm_judge_note"] = [HR_NOTES.get(int(a[2:]), "") for a in hr.audit_id]
hr["judge"] = JUDGE
hr.drop(columns=["label_class", "notes"]).to_csv(os.path.join(OUT, "audit_hr_flips_llm_judge.csv"), index=False)

# ---- match disagreements
md = pd.read_csv(os.path.join(AUD, "audit_match_disagreements_sample.csv"))
assert len(md) == 200
j, m, n = [], [], []
for a in md.audit_id:
    k = int(a[2:])
    if k in MD_NO: j.append("NO"); m.append(MD_NO[k] or ""); n.append("")
    elif k in MD_UNSURE: j.append("UNSURE"); m.append(""); n.append(MD_UNSURE[k])
    else: j.append("YES"); m.append(MD_YES_MODE.get(k, "")); n.append("")
md["llm_judge_correct"] = j; md["llm_judge_failure_mode"] = m; md["llm_judge_note"] = n; md["judge"] = JUDGE
md = md.drop(columns=["human_judgement_correct_YES_NO_UNSURE", "failure_mode_substring_fp_alias_numeric_format_other", "notes"])
md.to_csv(os.path.join(OUT, "audit_match_disagreements_llm_judge.csv"), index=False)
print(hr.llm_judge_class.value_counts().to_dict(), hr.llm_judge_search_failure.value_counts().to_dict())
print(pd.crosstab(md.stratum, md.llm_judge_correct))

# ---- E5 gold-removed: answer-side judgement only (passage-level leakage check needs corpus text; pending)
GR = {1:"ABSTAIN",2:"NO",3:"YES:alias",4:"NO",5:"ABSTAIN",6:"NO",7:"NO",8:"ABSTAIN",9:"ABSTAIN",10:"ABSTAIN",11:"NO",12:"ABSTAIN",13:"NO",14:"ABSTAIN",
      15:"UNSURE:time-dependent (DPA 2018 superseded DPA 1998)",16:"NO",17:"NO",18:"NO",19:"YES:alias",20:"YES:alias",21:"NO",22:"NO",23:"NO",24:"NO",25:"YES:numeric_format",
      26:"NO",27:"NO",28:"NO",29:"NO",30:"NO",31:"NO",32:"NO",33:"YES",34:"NO",35:"NO",36:"NO",37:"NO",38:"NO",39:"NO",40:"NO",41:"NO",42:"YES",43:"NO",44:"NO",45:"NO",
      46:"NO",47:"UNSURE:partial (Protestant vs United Methodist)",48:"NO",49:"NO",50:"YES",51:"NO",52:"UNSURE:'Princeps' is an emperor's title",53:"YES",54:"NO",55:"NO",
      56:"UNSURE:partial (seamount chain vs hotspot)",57:"NO",58:"NO",59:"NO",60:"NO"}
gr = pd.read_csv(os.path.join(AUD, "audit_e5_gold_removed_sample.csv"))
assert len(gr) == 60
v = [GR[int(a[2:])] for a in gr.audit_id]
gr["llm_judge_answer"] = [x.split(":")[0] for x in v]
gr["llm_judge_note"] = [x.split(":", 1)[1] if ":" in x else "" for x in v]
gr["gold_or_paraphrase_still_in_passages_YES_NO"] = "PENDING (needs Wikipedia-2018 passage text; not available in this environment)"
gr["judge"] = JUDGE
gr.drop(columns=["notes"]).to_csv(os.path.join(OUT, "audit_e5_gold_removed_llm_judge.csv"), index=False)
print(gr.llm_judge_answer.value_counts().to_dict())
