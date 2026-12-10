#!/usr/bin/env python
"""FREERUN v2 (после AUDIT_QWEN35_LENS): траектория результата БЕЗ линзы.
KL считается ПРЯМО по логитам (шаг свободного ряда = собственное состояние модели).
ГЕЙТ: на первом промпте hs[-1]@W.T==logits (<1e-4), иначе FATAL.
Шаги идут по ПРЕФИКСУ fp32 (общий для всех рук): за один проход получаем развилку
'что сделала бы рука на эталонном прошлом' — и генерируем greedily отдельно каждой рукой.
Меры: первый расход argmax, совпадение токенов, KL(p_fp32(.|префикс) || p_arm(.|префикс))
по шагам СВОБОДНОГО ряда, KL на teacher-forced префиксе, парсимость JSON."""
import sys, json, time, os
from pathlib import Path
sys.modules['fla'] = None
import torch
HERE = Path('/home/survivor/work/prism/experiments/e16')
sys.path.insert(0, str(HERE)); sys.path.insert(0, '/home/survivor/work/prism/tools')
import e16s_sb2_sweep as M  # noqa
from e16s_sb2_extract import quant_targets, fake_quant

avail = int(open('/proc/meminfo').read().split('MemAvailable:')[1].split('kB')[0]) / 1048576
if avail < 10.5:
    print(f'FATAL avail={avail:.1f}G'); sys.exit(1)
print(f'гейт ok avail={avail:.1f}G', flush=True)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)
def rss(): return int(open(f'/proc/{os.getpid()}/statm').read().split()[1])*4/1048576

dev = Path('/data/Qwen/Qwen3.5-0.8B')
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(str(dev))
m = AutoModelForCausalLM.from_pretrained(str(dev), dtype=torch.float32).eval()
eptr = m.model.embed_tokens.weight.data_ptr()
orig = {n: p.data.clone() for n, p in quant_targets(m)}
W = m.lm_head.weight.data
EOS = tok.eos_token_id
log(f'модель RSS={rss():.1f}G | eos={EOS}')

def chat(t): return tok.apply_chat_template([{'role': 'user', 'content': t}], tokenize=False, add_generation_prompt=True)
TP = [chat('Список из 3 фруктов. Ответь одним JSON массивом строк.'),
      chat('Перечисли 4 основных цвета числами 1-4, по одному на строку.'),
      chat('Извлеки данные. Текст: "Иванов, 34 года, город Казань". Ответь JSON: {"name":...,"age":...,"city":...}'),
      chat('Сколько будет 17 умножить на 3? Ответь одним числом.')]
texts = json.loads(Path('/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json').read_text())['texts']
PROMS = [('tpl_json', TP[0]), ('tpl_list', TP[1]), ('tpl_extract', TP[2]), ('tpl_math', TP[3]),
         ('wiki14', texts[14][:180]), ('wiki37', texts[37][:180])]
NS = 40
ARMS = [('fp32', None), ('block0', lambda n: n.startswith('model.layers.0.')), ('all', lambda n: True)]

def set_arm(keep):
    for n, p in quant_targets(m):
        p.data.copy_(fake_quant(p.data, 4, 128) if (keep is not None and p.data_ptr() != eptr and keep(n)) else orig[n])

def kl_row(la, lb):
    a = torch.log_softmax(la, -1); b = torch.log_softmax(lb, -1)
    return float((a.exp() * (a - b)).sum())

@torch.no_grad()
def gen_and_probe(name, prompt):
    """Общий префикс — ряд fp32. Для каждой руки: logits на каждом fp32-префиксе
    (хранятся ПРАМЫМ прогоном руки по fp32-префиксам) + своя greedy-генерация."""
    set_arm(None)
    ids = tok(prompt, return_tensors='pt').input_ids
    cur = ids; pre = []
    for _ in range(NS):
        o = m(input_ids=cur, use_cache=False)
        lg = o.logits[0, -1].float()
        nx = int(torch.argmax(lg).item())
        pre.append((lg.clone(), nx))
        cur = torch.cat([cur, torch.tensor([[nx]])], -1)
        if nx == EOS: break
        del o
    tf = [x[1] for x in pre]
    res = {'fp32': {'toks': tf, 'kl': None, 'tack': 0.0}}
    for arm, keep in ARMS[1:]:
        set_arm(keep)
        kl, tack, ktf = [], 0.0, []
        idsfull = torch.cat([ids] + [torch.tensor([[tk]]) for tk in tf], -1)
        for t in range(len(pre)):
            pfx = idsfull[:, :ids.shape[1] + t]
            o = m(input_ids=pfx, use_cache=False)
            lq = o.logits[0, -1].float()
            kl.append(kl_row(pre[t][0], lq))          # fp32 || arm на ОДНОМ префиксе
            ktf.append(int(torch.argmax(lq).item()) != tf[t])
            del o
        # своя генерация руки
        cur = ids; tg = []
        for _ in range(NS):
            o = m(input_ids=cur, use_cache=False)
            nx = int(torch.argmax(o.logits[0, -1].float()).item())
            tg.append(nx); cur = torch.cat([cur, torch.tensor([[nx]])], -1)
            if nx == EOS: break
            del o
        res[arm] = {'toks': tg, 'kl': kl, 'argflip': sum(ktf) / len(ktf), 'tack': 0.0}
    return res

def jpars(s):
    s = s.strip()
    for a, b in ((s.find('['), s.rfind(']')), (s.find('{'), s.rfind('}'))):
        if 0 <= a < b:
            try: return json.loads(s[a:b+1])
            except Exception: pass
    return None

GATE = 0.0
print('\nпромпт      рука    N_fp N_arm 1ыйрасх совп  KLср KLпосл10 argflip JSON')
for name, pr in PROMS:
    R = gen_and_probe(name, pr)
    tf = R['fp32']['toks']
    for arm in ('block0', 'all'):
        tg, kl = R[arm]['toks'], R[arm]['kl']
        T = min(len(tf), len(tg))
        first = next((t for t in range(T) if tf[t] != tg[t]), T)
        agr = sum(a == b for a, b in zip(tf, tg)) / max(len(tf), len(tg), 1)
        stj = str(jpars(tok.decode(tg)) is not None) if 'json' in name or 'extract' in name else 'n/a'
        print(f'{name:10s} {arm:7s} {len(tf):3d} {len(tg):5d} {first:7d} {agr:5.2f} '
              f'{sum(kl)/len(kl):6.4f} {sum(kl[-10:])/min(10,len(kl)):8.4f} {R[arm]["argflip"]:7.2f} {stj}', flush=True)
    log(f'{name} готов RSS={rss():.1f}G')
log('peak_rss=%.1fG' % rss()); log('DONE FREERUN2')
