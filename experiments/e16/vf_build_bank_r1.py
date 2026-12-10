#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VF ШАГ 0: детерминированный баннер фасет-набора (pilot 4x20) БЕЗ модели.
Гейты до данных (TZ r2.1: полоса 60-140 ОТЗЫВАЕТСЯ как произвольная до проверки корпуса;
истинный контроль — межфасетная спаренность: медианы различаются <15 токенов; абсолютные
длины печатаются; store-доки для сравнения: медиана 267 ток, обрезка 256 — pin-файл).
Банкер = sha256 канонического json.
Разрешённый прямой запуск: tokenizer-only, RSS << 1G (AGENTS п.12г)."""
import json, hashlib, statistics, sys
from transformers import AutoTokenizer

MP = '/data/Qwen/Qwen3.5-0.8B'
OUT = 'data/vfacet/bank_r1.json'

# ---- содержимое: (prompt, alts..., gold_idx_до_балансировки) ----
# LANG: cloze по смыслу/грамматике, 2 alt (шанс 0.5)
LANG = [
 ("The committee finally reached a decision after hours of heated discussion. The minutes recorded "
  "that the chair, speaking for the whole board, had made the final _ . "
  "Which word fits the blank best?", ["decision", "decide"]),
 ("Maria practiced the piano every evening for three years, yet at the recital her hands shook and "
  "she forgot the opening bars. Afterward she whispered that the performance had been a complete _ . "
  "Which word fits?", ["disaster", "disastrous"]),
 ("Please choose the grammatically correct sentence to finish the paragraph: The museum guards "
  "counted the visitors twice because they were not sure about the total. They said that _ fewer "
  "people than yesterday. Which variant is correct?", ["there were fewer", "there were less"]),
 ("He was so tired after the night shift that he could barely keep his eyes open, but he still "
  "drove carefully. By the time he reached the gate of his house, all he wanted _ . ", ["to sleep", "sleeping"]),
 ("The old library stayed closed for renovations, and readers grew impatient. When it finally "
  "reopened, the director admitted that the delay _ caused by a shortage of funds. Choose:", ["had been", "have been"]),
 ("In the sentence 'The team apologized to the customers for the long delay', which rewrite keeps "
  "the grammar correct when we make 'team' into plural members explicitly? The members of the team "
  "_ to the customers. Choose:", ["apologized", "apologizing"]),
 ("Choose the correct preposition: After weeks of negotiation, the two companies finally agreed "
  "_ the terms of the contract, although several managers remained unhappy about it.", ["on", "in"]),
 ("The little boy was afraid of the dark, so his father left a small lamp burning in the corridor. "
  "The light did not remove the darkness, but it made the darkness feel less _ . Which word fits?", ["threatening", "threaten"]),
 ("Select the correct relative clause: The scientist _ research focused on deep-sea vents received "
  "an international award last spring.", ["whose", "which"]),
 ("The recipe says to let the dough rise in a warm place until it doubles in size. If the kitchen "
  "is cold, the dough will rise much more slowly, and the bread may turn out _ . Choose:", ["dense", "density"]),
 ("Which continuation is grammatical: Neither of the two candidates _ able to answer the final "
  "question during the debate.", ["was", "were"]),
 ("The hikers checked the map twice because the trail had disappeared under fresh snow. They "
  "concluded that _ wrong with the printed version. Choose:", ["something was", "was something"]),
 ("Choose the correct form: By the time the surgeons finished the twelve-hour operation, they _ "
  "on their feet for almost twenty hours.", ["had been", "have been"]),
 ("The novel ends without explaining what happened to the sailor, and readers argue about it for "
  "years. Such an open ending is a deliberate _ of the author. Choose:", ["device", "advise"]),
 ("Fill the blank with the correct word: If the company had invested earlier, it _ the market crash "
  "much more easily.", ["would have survived", "would have survive"]),
 ("The teacher asked the students to hand in their essays by Friday. Two students, _ had missed the "
  "deadline before, asked for an extension.", ["who", "whom"]),
 ("Choose the grammatical option: She suggested _ the meeting to Monday because the minister could "
  "not attend on Friday.", ["postponing", "to postpone"]),
 ("The astronomer explained that the light from that galaxy left it millions of years ago, so we "
  "see the galaxy not as it is now but as it _ long ago.", ["was", "is"]),
 ("Select the correct sentence to close the note: The repairman promised to come at nine. It is "
  "already ten, and he still _ .", ["hasn't arrived", "didn't arrive"]),
 ("The dog refused the expensive food but happily ate the simple porridge that its owner had made. "
  "The veterinarian laughed and said that dogs often prefer _ they are used to.", ["what", "which"]),
]
# LOGIC: силлогизмы с выдуманными предикатами (0 знания), вопрос «обязательно ли верно».
# СОГЛАШЕНИЕ ИСТОЧНИКА: в каждой строке alts[0] = ВЕРНЫЙ ответ. Ревизия после само-аудита
# 10.12: в первой редакции порядок alts был косметический -> gold указывал на неверный текст
# на половине пунктов; вылечено явным порядком + независимым списком LOGIC_GOLD (кросс-гейт).
LOGIC = [
 ("In a distant valley every glim is an orn. Some orns are not blats. Question: is it NECESSARILY "
  "true that some glims are not blats? Answer:", ["no", "yes"]),
 ("All robots in the warehouse lift exactly one box each morning. Unit 7 is a robot in the "
  "warehouse, and today Unit 7 lifted two boxes, one of which was empty. Given only the first "
  "sentence as true, is the observed behavior of Unit 7 consistent with it? Answer:", ["no", "yes"]),
 ("Every bloom in Martha's garden opens when the sun rises. The moonflower, one of the blooms in "
  "her garden, did not open this morning. Question: must it be true that the sun did not rise "
  "this morning? Answer:", ["yes", "no"]),
 ("Some of the paintings in the hall are forgeries. All forgeries were painted after 1900. "
  "Question: is it NECESSARILY true that some paintings in the hall were painted after 1900? "
  "Answer:", ["yes", "no"]),
 ("No cat in the shelter has been vaccinated twice. Mischka has been vaccinated twice. Given the "
  "first sentence as true, is it NECESSARILY true that Mischka is not a cat in the shelter? "
  "Answer:", ["yes", "no"]),
 ("All spies in the novel speak French. Anna speaks French. Question: is it NECESSARILY true that "
  "Anna is a spy in the novel? Answer:", ["no", "yes"]),
 ("Each employee of the firm either works remotely or works from the office, never both. Petra is "
  "an employee and she does not work from the office. Question: must Petra work remotely? "
  "Answer:", ["yes", "no"]),
 ("Some mushrooms in the forest are poisonous, and all poisonous mushrooms in this forest are "
  "hidden under pine trees. Question: is it NECESSARILY true that some mushrooms hidden under pine "
  "trees in this forest are poisonous? Answer:", ["yes", "no"]),
 ("If the alarm rings, the guard wakes up. The guard woke up this time. Question: must the alarm "
  "have rung this time? Answer:", ["no", "yes"]),
 ("Every member of the choir can read music. No person who can read music is tone-deaf. Question: "
  "is it NECESSARILY true that no member of the choir is tone-deaf? Answer:", ["yes", "no"]),
 ("Most of the students in the class passed the test. Leo is a student in the class. Question: is "
  "it NECESSARILY true that Leo passed the test? Answer:", ["no", "yes"]),
 ("The pattern on the wall contains many squares, and all of them have four sides; some shapes "
  "with four sides in the pattern are not squares. Question: is it NECESSARILY true that some "
  "shapes with four sides in the pattern are squares? Answer:", ["yes", "no"]),
 ("The train is late whenever it rains heavily. Today the train is on time. Question: must it be "
  "true that it did not rain heavily today? Answer:", ["yes", "no"]),
 ("Some keys open the old door, and every key that opens the old door was made by a blacksmith. "
  "Question: must at least one key made by a blacksmith open the old door? Answer:", ["yes", "no"]),
 ("No honest witness enjoys repeating lies. Viktor enjoys repeating lies. Question: is it "
  "NECESSARILY true that Viktor is not an honest witness? Answer:", ["yes", "no"]),
 ("Either the letter was posted on Monday, or it was posted on Tuesday, or both. The letter was "
  "posted on Monday. Question: must the letter have NOT been posted on Tuesday? Answer:",
  ["no", "yes"]),
 ("All the twins in the photograph wear red hats. One child wearing a red hat in the photograph is "
  "not a twin. Question: is it NECESSARILY true that some child in the photograph does not wear a "
  "red hat? Answer:", ["no", "yes"]),
 ("Every door in the hostel locks automatically after ten o'clock. The side door, a door of the "
  "hostel, was found open at eleven. Must one conclude that this door failed to lock? Answer:",
  ["yes", "no"]),
 ("Some of the coins in the jar are silver, and all silver coins in the jar are old. Question: is "
  "it NECESSARILY true that some old coins in the jar are silver? Answer:", ["yes", "no"]),
 ("If a plant gets no light for a month, it dies. The fern was alive after two months in a dark "
  "cellar. Given the rule as true, is that observation consistent with it? Answer:", ["no", "yes"]),
]
# независимый кросс-чек верных ответов LOGIC (введён отдельно от порядка alts в списке выше)
LOGIC_GOLD = ["no","no","yes","yes","yes","no","yes","yes","no","yes",
              "no","yes","yes","yes","yes","no","no","yes","yes","no"]
# KNOW: факты общего круга, 2 alt (шанс 0.5)
KNOW = [
 ("In chemistry class the teacher wrote a single letter O on the periodic table and explained that "
  "this element is essential for breathing and makes up about a fifth of the air we inhale. Which "
  "element did she mean? Choose:", ["oxygen", "osmium"]),
 ("The Great Pyramid at Giza, the largest of the three pyramids on the plateau near Cairo, was "
  "built as a royal tomb more than four thousand years ago. Which ancient civilization built it? "
  "Choose:", ["the Egyptians", "the Romans"]),
 ("Sailors navigated by it for centuries, and it always shows Earth the same face because its "
  "rotation matches its orbit. Our planet's only natural satellite is called the: Choose:",
  ["Moon", "Titan"]),
 ("The Renaissance artist who painted the Mona Lisa also filled notebooks with mirror writing and "
  "sketches of flying machines. Who was he? Choose:", ["Leonardo da Vinci", "Vincent van Gogh"]),
 ("In human biology the organ roughly the size of a fist, with four chambers, that pumps blood "
  "through the body about a hundred thousand times a day is the: Choose:", ["heart", "liver"]),
 ("More than half of all Earth's water lies beneath it, and it covers a larger area than all the "
  "continents together. The largest ocean on Earth is the: Choose:", ["Pacific", "Atlantic"]),
 ("The old thermometer outside the kitchen window, checked by the cook before hanging the laundry, "
  "shows that pure water freezes at this temperature on the Celsius scale at sea level: Choose:",
  ["0", "32"]),
 ("The traveller changing money at the airport in Tokyo needed to ask for the local currency, "
  "which is the paper note and round coin used across Japan, called the: Choose:",
  ["yen", "yuan"]),
 ("The patent clerk in Bern who reworked space and time and published the theory of general "
  "relativity in nineteen fifteen was: Choose:", ["Albert Einstein", "Isaac Newton"]),
 ("Tourists arriving by train from Lyon head to the capital city of France, which is famous for "
  "the iron Eiffel Tower on the river Seine. This city is: Choose:", ["Paris", "Lyon"]),
 ("In the leaf, tiny green organelles convert sunlight, water and carbon dioxide into sugars and "
  "release oxygen; this process is called: Choose:", ["photosynthesis", "fermentation"]),
 ("Herodotus called its valley the gift of the annual floods; the longest river in Africa flows "
  "north into the Mediterranean. It is the: Choose:", ["Nile", "Amazon"]),
 ("In the most commonly taught school model, the landmasses of Earth are grouped into how many "
  "continents? Choose:", ["seven", "five"]),
 ("The party balloon floated to the ceiling, and the child who inhaled it from the party cylinder "
  "spoke in a squeaky voice; the lighter-than-air gas is: Choose:", ["helium", "hydrogen"]),
 ("The windmill-fighting knight of La Mancha rides in a novel written by which author? Choose:",
  ["Miguel de Cervantes", "William Shakespeare"]),
 ("In the garden lesson the children learned that the plant part which usually grows underground, "
  "anchors the plant and takes in water, is the: Choose:", ["root", "leaf"]),
 ("The hiker holding the compass knew that the needle's red end points north, so the direction "
  "directly opposite to north on the compass is: Choose:", ["south", "east"]),
 ("Half asleep in the kitchen, the man detected the smell of brewing coffee from two rooms away; "
  "the human sense he used is: Choose:", ["smell", "hearing"]),
 ("Through the small telescope the club watched the planet that looks rusty because iron oxide "
  "dust covers its surface; this Red Planet is: Choose:", ["Mars", "Venus"]),
 ("In geometry lesson the teacher drew a closed polygon with exactly five straight sides and "
  "asked its name; it is called a: Choose:", ["pentagon", "hexagon"]),
]
# MATH: 4 alt, арифметика 1-2 шага (шанс 0.25)
MATH = [
 ("A baker made 48 loaves of bread in the morning. By noon he had sold 27 loaves, and in the "
  "afternoon he baked 15 more. How many loaves did he then have available, counting nothing else? "
  "Choose:", ["36", "34", "46", "90"]),
 ("One notebook costs 7 coins. Anna buys 6 notebooks and pays with a 50-coin note. How many coins "
  "should she get as change? Choose:", ["8", "7", "12", "42"]),
 ("A train travels 90 kilometers in one hour. At the same speed, how many kilometers does it "
  "travel in 4 hours? Choose:", ["360", "340", "180", "450"]),
 ("A school bus makes 3 trips in the morning and 3 trips in the evening, carrying 24 children each "
  "trip. How many children does one bus transport in a day? Choose:", ["144", "72", "124", "96"]),
 ("Tom collected 63 stamps. He gave a third of them to his sister. How many stamps does Tom have "
  "left? Choose:", ["42", "21", "31", "20"]),
 ("A rectangle is 12 meters long and 5 meters wide. What is its perimeter in meters? Choose:",
  ["34", "60", "17", "30"]),
 ("The cinema has 9 rows with 14 seats in each row. All seats were sold at 6 coins each. How many "
  "coins did the cinema take in? Choose:", ["756", "657", "576", "126"]),
 ("A jar of honey weighs 800 grams with the jar; the empty jar weighs 250 grams. How much do the "
  "honey contents weigh in grams? Choose:", ["550", "650", "450", "1050"]),
 ("Lisa reads 20 pages every evening. How many pages will she read in 11 evenings? Choose:",
  ["220", "210", "200", "230"]),
 ("A farmer had 100 eggs. He broke 14 while carrying them to market, then sold 51 at the stall. "
  "How many eggs did he bring home? Choose:", ["35", "37", "65", "33"]),
 ("Three friends split a bill of 75 coins equally. How many coins does each friend pay? Choose:",
  ["25", "24", "30", "23"]),
 ("A factory packs 8 pens into each box. How many full boxes can be packed from 100 pens? Choose:",
  ["12", "13", "11", "14"]),
 ("The temperature was 3 degrees below zero at night and rose by 9 degrees by noon. What is the "
  "noon temperature in degrees Celsius? Choose:", ["6", "-6", "12", "-12"]),
 ("A book has 240 pages. Petr read half of it on Saturday and a quarter of the whole book on "
  "Sunday. How many pages are left unread? Choose:", ["60", "80", "120", "180"]),
 ("One meter of ribbon costs 4 coins. How many coins do 7 meters cost? Choose:", ["28", "24", "32", "11"]),
 ("There are 25 children in each of 4 classes. 18 children went on a trip. How many children stayed "
  "behind? Choose:", ["82", "80", "100", "78"]),
 ("A pizza was cut into 8 equal slices. A family ate 5 slices. What fraction of the pizza is left? "
  "Choose:", ["3/8", "5/8", "2/8", "1/2"]),
 ("Half of a number equals 34. What is the number? Choose:", ["68", "17", "64", "72"]),
 ("A cyclist rode 45 kilometers in 3 hours. What was his average speed in kilometers per hour? "
  "Choose:", ["15", "12", "18", "135"]),
 ("In a box there are 6 red balls and 4 blue balls. What is the probability of drawing a red ball "
  "at random, as a fraction? Choose:", ["6/10", "4/10", "1/2", "10/6"]),
]
FAC = {'LANG': (LANG, 2), 'LOGIC': (LOGIC, 2), 'KNOW': (KNOW, 2), 'MATH': (MATH, 4)}

def main():
    tok = AutoTokenizer.from_pretrained(MP)
    bank, shas = {}, []
    for fac, (items, k) in FAC.items():
        rows = []
        for i, (pr, alts) in enumerate(items):
            assert len(alts) == k, (fac, i)
            gold_text = alts[0]                       # СОГЛАШЕНИЕ: верный alt в источнике — [0]
            if fac == 'LOGIC':
                assert gold_text == LOGIC_GOLD[i], (i, gold_text, LOGIC_GOLD[i])  # кросс-гейт
            target = i % k                            # round-robin ПОЗИЦИЯ верного alt
            rot = [None] * k
            rot[target] = gold_text
            w = list(alts[1:]);
            wi = 0
            for j in range(k):
                if rot[j] is None:
                    rot[j] = w[wi]; wi += 1
            assert rot[target] == gold_text and wi == k - 1, (fac, i)
            rows.append({'id': f'{fac}{i:02d}', 'prompt': pr, 'alts': rot, 'gold': target,
                         'gold_text': gold_text})
        bank[fac] = rows
    # гейты длин ПОСЛЕ балансировки (балансировка длины не меняет)
    meds = []
    for fac, rows in bank.items():
        L = [len(tok(r['prompt'], add_special_tokens=False).input_ids) for r in rows]
        Lmax = [len(tok(r['prompt'] + ' ' + a, add_special_tokens=False).input_ids)
                for r in rows for a in r['alts']]
        assert min(L) >= 15 and max(L) <= 160, (fac, min(L), max(L))
        assert max(Lmax) <= 190, (fac, max(Lmax))
        m = statistics.median(L); meds.append(m)
        pos = sorted(r['gold'] for r in rows)
        print(f'@@LINE bank {fac} n={len(rows)} prompt_tok[{min(L)}..{max(L)}] med={m} '
              f'prompt+alt_max={max(Lmax)} pos={ {p: pos.count(p) for p in set(pos)} }')
    assert max(meds) - min(meds) < 15, ('медианы фасетов расходятся', meds)
    canon = json.dumps(bank, ensure_ascii=False, sort_keys=True)
    sha = hashlib.sha256(canon.encode()).hexdigest()
    import os; os.makedirs('data/vfacet', exist_ok=True)
    with open(OUT, 'w') as f:
        f.write(canon)
    print(f'@@LINE bank_frozen n={sum(len(v) for v in bank.values())} sha256={sha}')
    print('VF_BANK_DONE')

if __name__ == '__main__':
    sys.exit(main())
