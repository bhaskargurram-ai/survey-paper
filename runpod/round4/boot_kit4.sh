#!/bin/bash
# RunPod bootstrap: SEARCHCAL Round 3 GPU kit (runpod_gpu_kit). Kit zip fetched from survey-paper branch KIT_BRANCH.
# Env: MAXH, POD_NAME, HF_TOKEN, RUNPOD_API_KEY / RUNPOD_POD_ID (set by RunPod).
set -u
T0=$(date +%s)
W=/workspace; mkdir -p $W/pub
LOG=$W/pub/log.txt; exec > >(tee -a $LOG) 2>&1
echo "boot $(date -u) pod=${POD_NAME:-?} hf_token=$([ -n "${HF_TOKEN:-}" ] && echo set || echo missing)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2; df -h $W | tail -1
ph(){ echo "$1" > $W/pub/phase; echo "[$(date -u +%T)] phase: $1"; }
selfkill(){ echo "self-terminating: $1"; sleep 5
  curl -sf -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'content-type: application/json' https://api.runpod.io/graphql \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" || \
  curl -sf -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID"; }
( sleep $(python3 -c "print(int(float('${MAXH:-9}')*3600))"); selfkill "hit MAXH" ) &
(cd $W/pub && python3 -m http.server 8000 >/dev/null 2>&1) &
ph installing
export PIP_ROOT_USER_ACTION=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export SC_DATA=$W/sc_data HF_HOME=$W/hf
cd $W && git clone -q --depth 1 -b ${KIT_BRANCH:-claude/project-thread-llu6e9} https://github.com/bhaskargurram-ai/survey-paper kitsrc && \
  python3 -c "import zipfile; zipfile.ZipFile('$W/kitsrc/runpod/round4/searchcal_runpod_gpu_kit_r4.zip').extractall('$W')" && rm -rf $W/kitsrc
K=$W/runpod_gpu_kit; ls $K | head -30
# faiss: use the pod's real CPU quota, not the host core count (os.cpu_count() sees all host cores -> OpenMP thrash)
Q=$(python3 - <<'PY'
import os
n=0
try:
    a,b=open('/sys/fs/cgroup/cpu.max').read().split()
    if a!='max': n=int(int(a)/int(b))
except Exception: pass
if not n:
    try:
        q=int(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read()); p=int(open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())
        if q>0: n=q//p
    except Exception: pass
print(max(4, min(n or 16, 32)))
PY
)
export FAISS_THREADS=$Q OMP_NUM_THREADS=$Q MKL_NUM_THREADS=$Q; echo "cpu quota threads=$Q"
sed -i 's/faiss.omp_set_num_threads(os.cpu_count() or 4)/faiss.omp_set_num_threads(int(os.environ.get("FAISS_THREADS", "16")))/' $K/wts/retrieval.py
grep -n "omp_set_num_threads" $K/wts/retrieval.py
which pip || ln -s $(which pip3) /usr/local/bin/pip
# known-good vLLM stack on these RunPod images (same as the earlier SEARCHCAL pods), then the kit's requirements
pip install -q --ignore-installed blinker 2>&1 | tail -1
pip install -q "vllm==0.34.0" accelerate 2>&1 | tail -3
pip install -q -U "huggingface_hub>=2.0" "protobuf>=7.36.1" 2>&1 | tail -2
python3 -c "import cutlass" 2>/dev/null || pip install -q "nvidia-cutlass-dsl==4.8.0" 2>&1 | tail -1
python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"
save(){ tar czf $W/pub/results.tgz.tmp -C $K outputs logs timing_log.json 2>/dev/null; mv $W/pub/results.tgz.tmp $W/pub/results.tgz
        [ -f $K/runpod_gpu_outputs_r4.zip ] && cp $K/runpod_gpu_outputs_r4.zip $W/pub/; }
( while true; do sleep 300; save; done ) &
SAVER=$!
ph "setup_pod (java, pip, e5 vectors, corpus, IVF-PQ build, BM25)"
cd $K && bash setup_pod.sh; rc=$?
echo "[$(date -u +%T)] setup_pod rc=$rc"
python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
if [ $rc -ne 0 ]; then echo "retrying setup_pod once"; bash setup_pod.sh; rc=$?; fi
if [ $rc -ne 0 ]; then ph "failed: setup_pod rc=$rc"; save; sleep 900; selfkill "setup failed"; exit 1; fi
for j in ${KIT_JOBS:-05 06 07 08}; do
  ph "job $j"
  bash run_all_gpu.sh $j; echo "[$(date -u +%T)] job $j rc=$?"; save
done
ph "retry pass"; bash run_all_gpu.sh ${KIT_JOBS:-05 06 07 08}; echo "[$(date -u +%T)] final run_all rc=$?"
kill $SAVER; save; ls -la $K/runpod_gpu_outputs_r4.zip
echo "done" > $W/pub/phase; echo "all done $(date -u), $(( ($(date +%s)-T0)/60 )) min"
sleep 900; selfkill "done"
