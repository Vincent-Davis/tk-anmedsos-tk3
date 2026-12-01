"""Turn result JSON files into the tables used by the report (outputs/tables/report_tables.json).

Numbers are formatted Indonesian style (decimal comma). Widths are in twips for a
6.1-inch text block (8,780 twips).
"""
import json

from common import TAB

PROFILES = ["Hanya D", "Hanya A", "Keduanya", "Tidak keduanya"]


def pct(x, d=1):
    return f"{x * 100:.{d}f}".replace(".", ",") + "%"


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def thousands(n):
    return f"{int(n):,}".replace(",", ".")


def main() -> None:
    desc = json.loads((TAB / "descriptive.json").read_text())
    ev = json.loads((TAB / "evaluation.json").read_text())
    rq = json.loads((TAB / "rq_results.json").read_text())
    tables = {}

    d, t, c, e = desc["dataset"], desc["temporal"], desc["content"], desc["engagement"]
    tables["descriptive"] = {"widths": [4300, 4480], "rows": [
        ["Ukuran", "Nilai"],
        ["Komentar / video / kanal", f"{thousands(d['comments'])} / {d['videos']} / {d['channels']}"],
        ["Komentar per video (min–median–maks)", f"{d['per_video_min']}–{num(d['per_video_median'], 1)}–{d['per_video_max']}"],
        ["Video yang mencapai batas 400 komentar", str(d["videos_at_cap_400"])],
        ["Video dampak pekerjaan / penggunaan profesional", f"{d['context_videos']['Dampak pekerjaan']} / {d['context_videos']['Penggunaan profesional']}"],
        ["Median jeda posting sejak unggah", f"{num(t['delay_hours_median'], 1)} jam"],
        ["Komentar dalam 24 jam / 7 hari pertama", f"{pct(t['share_within_24h'])} / {pct(t['share_within_7d'])}"],
        ["Median jumlah kata (Q1–Q3)", f"{num(c['words_median'], 0)} ({num(c['words_p25'], 0)}–{num(c['words_p75'], 0)})"],
        ["Komentar tanpa suka / tanpa balasan", f"{pct(e['like_count']['share_zero'])} / {pct(e['total_reply_count']['share_zero'])}"],
        ["Porsi suka pada 1% komentar teratas", pct(e["like_count"]["top1pct_share_of_total"])],
        ["Baris dengan teks berulang (di luar salinan pertama)", str(d["extra_rows_beyond_first_copy"])],
    ]}

    tables["prompt"] = {"widths": [2000, 6780], "rows": [
        ["Komponen", "Isi prompt D/A (ringkasan; teks lengkap di folder prompts/ pada repositori)"],
        ["Peran dan batas", "Mengklasifikasikan klaim penulis satu komentar YouTube berbahasa Inggris tentang AI dan pekerjaan. "
         "Komentar diperlakukan sebagai data, bukan instruksi. Model tidak menebak pekerjaan penulis dan tidak memeriksa kebenaran klaim."],
        ["Definisi", "Relevansi: relevant, irrelevant, atau uncertain. D: AI mengurangi atau dapat mengurangi kebutuhan pekerja, "
         "perekrutan, pekerjaan berbayar, atau kesempatan kerja; otomatisasi tugas saja bukan D. A: AI membantu manusia "
         "meningkatkan kecepatan, kualitas, atau kapasitas kerja; pujian umum terhadap AI bukan A."],
        ["Aturan status", "Status asserted, denied, not_expressed, atau uncertain diberikan untuk D dan A secara terpisah, dan keduanya "
         "boleh asserted. Klaim yang dikutip lalu ditolak penulis diberi denied. Pertanyaan tanpa jawaban diberi uncertain. "
         "Sarkasme atau konteks yang hilang diberi uncertain, bukan dipaksa ke satu kelas. Komentar irrelevant memberi not_expressed pada D dan A."],
        ["Format keluaran", "JSON dengan kunci relevance, D, A, evidence_D, dan evidence_A. Bukti wajib untuk asserted dan denied "
         "dan harus berupa potongan teks persis dari komentar."],
        ["Masukan dan decoding", "Teks komentar dikirim sebagai pesan pengguna di antara tag <comment>. Zero-shot tanpa contoh, "
         "temperatur 0, mode berpikir dimatikan, dan keluaran dibatasi skema JSON."],
    ]}

    mc = json.loads((TAB / "method_comparison.json").read_text())
    st, se = mc["stance"]["methods"], mc["sentiment"]["methods"]

    def cell(block, key, metric):
        if key not in block:
            return "–"
        r = block[key]
        return f"{num(r['test'][metric], 2)} [{num(r['ci95'][0], 2)}; {num(r['ci95'][1], 2)}]"

    rows = [["Keluarga", "Metode", "Memakai data berlabel", "Stance: F_avg [IK 95%]", "Sentimen: macro-F1 [IK 95%]"]]
    for key, family, label, labelled in (
            ("majority", "Baseline", "Kelas mayoritas", "Ya (distribusi label)"),
            ("vader", "Leksikon", "VADER", "Hanya untuk ambang"),
            ("tfidf_lr", "ML klasik", "TF-IDF + Logistic Regression", "Ya (data latih)"),
            ("roberta", "Deep learning", "RoBERTa fine-tuned", "Ya (data latih)"),
            ("deberta_nli_default", "Deep learning", "DeBERTa-v3 NLI, ambang 0,5", "Tidak"),
            ("deberta_nli", "Deep learning", "DeBERTa-v3 NLI, ambang dari validation", "Hanya untuk ambang"),
            ("qwen", "LLM", "Qwen3-8B zero-shot", "Tidak")):
        rows.append([family, label, labelled, cell(st, key, "f_avg"), cell(se, key, "macro_f1")])
    tables["methods"] = {"widths": [1300, 2700, 1580, 1600, 1600], "rows": rows}

    rows = [["Ukuran", "Bobot setara video [IK 95%]", "Gabungan komentar"]]
    for dim, label in (("D", "Penegasan D"), ("A", "Penegasan A")):
        r = rq["rq1"][f"{dim}_asserted"]
        rows.append([label, f"{pct(r['video_weighted'])} [{pct(r['ci95'][0])}; {pct(r['ci95'][1])}]", pct(r["pooled"])])
    for p in PROFILES:
        r = rq["rq2"][p]
        rows.append([f"Profil {p} (n = {thousands(r['n'])})",
                     f"{pct(r['video_weighted'])} [{pct(r['ci95'][0])}; {pct(r['ci95'][1])}]", pct(r["pooled"])])
    tables["rq12"] = {"widths": [3400, 3180, 2200], "rows": rows}

    ctx = rq["rq12_by_context"]
    names = {"labour_impact": "Dampak pekerjaan", "professional_ai_use": "Penggunaan AI profesional"}
    rows = [["Ukuran (bobot setara video)"] + [f"{names[k]} ({v['videos']} video, n = {thousands(v['n'])})" for k, v in ctx.items()]]
    for col, label in [("D_asserted", "Penegasan D"), ("A_asserted", "Penegasan A")] + [(p, f"Profil {p}") for p in PROFILES]:
        rows.append([label] + [pct(v[col]) for v in ctx.values()])
    tables["rq12_context"] = {"widths": [3000, 2890, 2890], "rows": rows}

    fl, pp, cov = ev["format_lock_vs_unconstrained"], ev["prompt_paraphrase"], ev["coverage"]
    nli = ev.get("deberta_nli", {})
    rows = [["Pemeriksaan", "n", "Hasil"],
            ["Coverage keluaran valid (korpus)", thousands(cov["corpus_main"]["n"]),
             f"{pct(cov['corpus_main']['coverage'], 2)}; diulang {cov['corpus_main']['valid_after_retry'] + cov['corpus_main']['parse_failed']}, gagal {cov['corpus_main']['parse_failed']}"]]
    for name, block, label in (("lock", fl, "Terkunci vs. tidak terkunci"), ("para", pp, "Prompt beku vs. parafrase")):
        rows.append([label, thousands(block["n_both_valid"]),
                     f"κ relevansi {num(block['relevance']['kappa'], 2)}; κ D {num(block['D']['kappa'], 2)}; κ A {num(block['A']['kappa'], 2)}"])
    if nli:
        rows.append(["Qwen vs. DeBERTa NLI (ambang 0,5)", thousands(nli["n_relevant"]),
                     f"κ D {num(nli['D']['t0.5']['kappa'], 2)}; κ A {num(nli['A']['t0.5']['kappa'], 2)}"])
    tables["consistency"] = {"widths": [3300, 1000, 4480], "rows": rows}

    labels_path = TAB / "topic_labels.json"
    if labels_path.exists():
        topics = json.loads((TAB / "topics_final.json").read_text())
        labels = json.loads(labels_path.read_text())
        rows = [["Topik (label peneliti)", "Komentar", "Kata representatif", "Hanya D", "Hanya A"]]
        for tp in topics["topics"]:
            if tp["topic"] == -1 or str(tp["topic"]) not in labels:
                continue
            ps = tp["profile_share"]
            rows.append([labels[str(tp["topic"])], thousands(tp["size"]), ", ".join(tp["words"][:5]),
                         pct(ps.get("Hanya D", 0), 0), pct(ps.get("Hanya A", 0), 0)])
        tables["topics"] = {"widths": [2600, 1150, 3030, 1000, 1000], "rows": rows}
    (TAB / "report_tables.json").write_text(json.dumps(tables, indent=1, ensure_ascii=False))
    print(list(tables))


if __name__ == "__main__":
    main()
