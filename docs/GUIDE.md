# GUIDE — A se Z (Roman Urdu)

Is guide ko order mein follow karo. Har step ka **exit criterion** hai: jab tak woh na ho, aglay step par mat jao.

## 0. Pehle yeh samajh lo (honest status)
* Code synthetic data par test hua hai (24 tests). **Real Spider + real LLM par abhi tak nahi chala.** Pehli real
  run mein kuch cheezein adjust karni pad sakti hain: HF generation, Dr.Spider file layout, test-suite wrapper.
* Koi bhi number paper mein tab tak nahi jata jab tak woh `manifest.json` se trace na ho.
* Novelty abhi confirm nahi. Akhri literature search ke baad hi "to our knowledge, as of <date>..." likho.

## 1. Setup (laptop)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,extra]"
python scripts/run_tests.py            # exit: 24/24 passed
tsqlrel synthetic --out runs/synthetic # exit: finishes, plots par SYNTHETIC likha ho
```

## 2. Spider download aur check
1. https://yale-lily.github.io/spider se Spider download karo, `data/spider/` mein rakho
   (`dev.json`, `tables.json`, `database/`). Licence page par check karo aur `docs/MODELS.md` mein likho.
2. `chmod -R a-w data/spider/database` (databases ko accidental write se bachao).
3. `tsqlrel check-data --spider-dir data/spider` — **exit:** 1034 questions, 20 databases, missing 0, gold_not_executing 0.
   Agar `gold_not_executing > 0` ho to un examples ko "unjudged" gina jata hai (table mein `label_exec = -1`).

## 3. Perturbation audit (zaroori)
```bash
tsqlrel prepare --config configs/spider_dev_qwen7b.yaml
tsqlrel audit   --config configs/spider_dev_qwen7b.yaml --families word_swap synonym --n 100
```
`runs/.../audit_<family>.csv` kholo aur last column mein `y/n` likho: kya perturbed sawal ka matlab wahi hai?
Jo family 90% se kam meaning-preserving ho, usko paper mein "stress test" likho, "meaning-preserving robustness" nahi.

## 4. Model choose karo
`configs/spider_dev_qwen7b.yaml` mein default Qwen2.5-Coder-7B-Instruct hai. Model card par licence check karo,
`docs/MODELS.md` bharo. Kam az kam ek aur model (idealy SQL-specialist) baad mein add karo (naye config se).

## 5. GPU par generation (Kaggle/Colab)
1. Project folder (aur `runs/<run>/prompts/` — **labels.jsonl upload mat karo**) upload karo.
2. `notebooks/kaggle_generate.py` ke cells chalao. Pehle `tsqlrel selftest ...`.
   **Exit:** 3 questions ka SQL sahi print ho; resolved revision hash copy karke config ke `revision:` mein daalo.
3. Smoke test: `configs/smoke_test.yaml` (50 questions). Time aur VRAM note karo. Smoke results report nahi hote.
4. Full run: `tsqlrel generate --config ...` — resumable hai; session timeout ho to dobara wohi command.
   Andaza: 1034 × 8 sets × (1 greedy + 5 samples). 16GB GPU par yeh kai ghante/sessions le sakta hai; time
   pehle smoke test se napo, phir `limit` ya `n_samples` adjust karo (aur preregistration mein likho).
5. `runs/<run>/generations/<model_tag>/` download karke laptop par `runs/<run>/` mein rakho.

## 6. Table aur analysis (laptop)
```bash
tsqlrel build-table --config configs/spider_dev_qwen7b.yaml     # features + labels
tsqlrel analyze     --config configs/spider_dev_qwen7b.yaml     # tables, plots, manifest
tsqlrel latex --results runs/spider_dev_qwen7b/results_<tag> --out paper/tables
```
`build-table` ke print mein har family ka accuracy aur **unjudged** count dekho.

## 7. Konsa output kis sawal ka jawab hai
| Sawal | File | Kaise parhna hai |
|---|---|---|
| RQ1a: perturbation se accuracy / signal quality kitni badli? | `table_per_family.csv`, `table_delta_vs_clean.csv` | paired delta + Holm-adjusted p; CI database-cluster bootstrap se |
| RQ1b: calibration kyun toota — base rate ya discrimination? | `table_decomposition.csv` | `share_ece_removed_oracle` bara aur AUROC ~same ⇒ prevalence shift. EM column label-free hai |
| RQ2: kaun sa signal group kaam ka? | `table_ablation.csv`, `table_baselines.csv` | `leave_out` mein d_auroc ka girna = group important |
| RQ3: clean calibration transfer hoti hai? | `table_transfer.csv` | `clean_fit` vs `mixed_loo` vs `family_fit` (Brier, ECE, sel_acc@80%) |
| Confident errors | `confident_error_share` (per_family) | wrong answers jin par saare candidates agree the |
| Cost | `table_efficiency.csv` | sec, sequences, tokens per question |

## 8. Jo cheezein tumhein khud verify karni hain (unverified)
1. **HF backend**: selftest. Agar `compute_transition_scores` ya chat template error de to transformers version check karo.
2. **Dr.Spider**: repo download karo, uska asli layout dekho, har question set ko `{question, query, db_id}` JSON list mein
   convert karo (chhota script tum likho/mujhse likhwao jab layout bhejo), phir `external_sets` mein daalo. Perturbed
   databases (schema perturbation sets) ke liye `db_root` alag chahiye — yeh abhi supported nahi, sirf question sets use karo.
3. **Test-suite evaluator**: `testsuite.py` ek *unverified* wrapper hai. 5–10 known examples par check karo
   (jo query lenient exec-match mein pass ho magar test-suite mein fail). Jab tak verify na ho, `label_exec` primary
   rakho aur limitation likho.
4. **EM base-rate correction**: label-shift literature (Saerens et al. 2002 wagaira) khud padh kar novelty check karo.
   Synthetic run mein yeh kabhi kabhi *worsen* karta hai kyunke features ki distribution bhi shift hoti hai — real data par
   yeh result jo bhi aaye, report karo.

## 9. Sanity checks jo har bar karo
* `prompts/*.jsonl` mein `gold_sql` nahi (prepare khud assert karta hai).
* Clean accuracy published numbers ke qareeb ho (7B model Spider dev par): agar bohat door hai to prompt/extraction bug dhundo
  (`greedy_sql` empty to nahi? `extract_sql` check karo).
* Har family mein `n` aur `n_db` dekho; chhoti `n` wali family par strong claim mat karo.
* Seeds: `seed`, `perturb_seed` config mein; kam az kam 3 seeds par robustness check (sampling + bootstrap).

## 10. Paper ke liye
* Preregistration: analysis chalane se pehle hypotheses, families, metrics, thresholds ek file mein likho aur git tag lagao.
* Error analysis: kam az kam 100 ghalat jawab haath se parho; taxonomy table banao.
* Threats to validity: oracle noise, contamination, kam databases, meaning drift, single benchmark family.
* Jahan venue/university rule kare, AI-assistance disclose karo; tum har choice explain karne ke zimmedar ho.
* Abstract/conclusion mein koi number likhne se pehle manifest check karo.

## 11. Is code ko khud samajhne ka tareeqa
Har module ke saath uska test parho (`tests/`): metrics ke tests formulas ka matlab dikhate hain (AUROC = P(correct > wrong),
constant score ⇒ base accuracy, cluster bootstrap kyun). Ek test jaan bujh kar tod kar dekho ke kaunsa fail hota hai.
