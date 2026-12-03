"""S11: «важные» токены против «близких» — при равном числе видимых.  Стадия ~15 мин T4.

Зачем: все ограничения внимания в S1-S10 были диагональной полосой (phi_lib.window_mask:
j >= i-span+1), т.е. менялось РАССТОЯНИЕ, а оно в этом дизайне склеено с ЧИСЛОМ видимых
токенов. Отбор по важности (какие именно токены видит запрос) не проверялся ни разу,
поэтому T31 «нужно 3-8 соседних токенов» не отличает:
  (A) важна близость  vs  (B) важно число информативных токенов.

Дизайн: ПОЛНЫЙ причинный диапазон, видимыми оставлены k токенов, выбранных построчно по
весу внимания (topk_mid / topk_all / topk_avg2 / topk_nosink) против контролей:
  win         — k ближайших причинных (реплика S7, медиана дистанции известна)
  rand        — k случайных из видимых (пол «нет содержания»)
  rand_in_win — k случайных ИЗ ТЕХ ЖЕ k ближайших (равный профиль дистанций, другой состав)
  shufsel     — ключи по вниманию ДРУГОГО дока той же длины (null по содержанию)
k in {1,2,4,8}. Пре-регистрация, дерево вердикта и исходы — docs/TZ_S11_importance.md.

Артефакт: results/theory_phi/s11.json, маркер S11_DONE.
"""
STAGE = os.environ.get("S11_STAGE_NAME", "s11")   # r2c-запуски: "s11r2c" (не перезаписывать r1-артефакт)
MARKER = "S11_DONE"
MODELS = [
    ("gpt2-124M", "gpt2"),                        # дешёвые первыми: бюджет-гейт перед каждой
    ("opt-125m", "facebook/opt-125m"),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B"),
]
KS = [1, 2, 4, 8]
ARMS = ["topk_mid", "topk_all", "topk_avg2", "topk_nosink", "win", "rand", "shufrows"]
KMAX = max(KS)
ROWS0 = 18            # строки i>=ROWS0 для описательного phi_tail и для overlap/junk
K_MAIN = 4            # основной контраст (дистанции win и topk сопоставимы именно здесь)
FP32_MODEL = "gpt2-124M"   # контроль bf16-vs-fp32: 4 дока x k=4 x 3 плеча (r1-режим)
FP32_ARMS = ["win", "topk_nosink", "topk_all"]
RAND2_K = 4           # второй сид rand при k=4 (разброс жребия, не новый контраст)

# ---------------------------------------------------------------------------
# S11 r2c (TZ_S11_fix_r2c.md §7). r1-часть стадии не меняется; r2c — аддитивный проход:
#   - ось A: перестановка весов внутри фиксированного носителя (механизм дословно из
#     пилота experiments/_audit_checks/phi_s11_pilot_r2c.py — тот, что воспроизвёл
#     пречек-JSON битово), точный перестановочный нуль, P=8 (perm_w4s: P=4);
#   - ось B: пары без конфаунда offset-1 (pair34/pair25 — primary; pair14/pair23 — контроль);
#   - ROWMIN_arm = max(4, max(offsets)): pair25 → 5, остальные → 4 (TZ §1, патч r2c.1);
#   - контрасты оси B — на ОБЩИХ строках i >= max(ROWMIN_a, ROWMIN_b), медиана по-доковых разностей;
#   - доки r2c: режим "8" (локальная реплика) — 8 TEXTS-доков; режим "full" (Kaggle) —
#     n_model доков из ФИКСИРОВАНного пула R2C_DOCS (TZ §5.4: список закреплён до прогона).
# Режимы: env S11_R2C_MODE="8"|"full" (дефолт "8"), S11_R2C_NMODEL="gpt2-124M=18,opt-125m=40,SmolLM2-1.7B=40",
# S11_STAGE_NAME="s11"|"s11r2c" (имя стадии/артефакта; r2c-запуски — "s11r2c", чтобы не
# перезаписать r1-артефакт results/kaggle_out/phi-s11/...).
import zlib as _zlib_r2c  # noqa: E402

S11_R2C_MODE = os.environ.get("S11_R2C_MODE", "8")
R2C_NMODEL = {}
for _p in os.environ.get("S11_R2C_NMODEL", "gpt2-124M=18,opt-125m=40,SmolLM2-1.7B=40").split(","):
    if "=" in _p:
        _n, _v = _p.split("=", 1)
        R2C_NMODEL[_n.strip()] = int(_v)

P_PERM = 8
SEED_R2C = 17          # seed = crc32(doc) % 2^31 + 17 — тот же, что в пречеке/пилоте
KMAX_R2C = 10
MAXLEN_R2C = 320

ARMS_R2C = {
    "pair34": ((3, 4), 4),
    "pair25": ((2, 5), 5),
    "pair14": ((1, 4), 4),
    "pair23": ((2, 3), 4),
}
PERM_ARMS = {
    "perm_w4": ((1, 2, 3, 4), 4, P_PERM),
    "perm_w4k": ("sink4", 4, P_PERM),
    "perm_w4s": ((0, 1, 2, 3), 4, 4),
}
CONTRASTS_R2C = {
    "P34_minus_P25": ("pair34", "pair25"),
    "P23_minus_P14": ("pair23", "pair14"),
    "P25_minus_P14": ("pair25", "pair14"),
    "P34_minus_P23": ("pair34", "pair23"),
}
R2C_ALL_ARMS = list(ARMS_R2C) + list(PERM_ARMS)
DOSE_DOC = "chat_pair"    # TZ §6.2: доза-лестница фиксирована: gpt2-124M × док с T=126 = chat_pair
PILOT_REF = {
    # r2c.3 (30.11, TZ-ревизия TZ_S11_fix_r2c_r2.md): merged-артефакт dim-3 пилота
    # (cpu:fp32 + cuda:bf16); sd = max по платформам (sd_max), n_model по r2c §5.4.
    # (dim-2 пилот r2c.1/2 зафиксирован в git 825e8fb как *_dim2.json.)
    "path": "results/local_probe/s11_pilot_r2c.json",
    "sha256": "a5f76015dff029b734c42ff9f5f97d42a5820adedf39ae3853e8e8167e99f900",
    "sd_perm": {"gpt2-124M": 0.0579, "opt-125m": 0.1056, "SmolLM2-1.7B": 0.0712},
    "sd_shape": {"gpt2-124M": 0.0457, "opt-125m": 0.0242, "SmolLM2-1.7B": 0.0972},
    "n_model": {"gpt2-124M": 26, "opt-125m": 40, "SmolLM2-1.7B": 40},
}

# R2C_DOCS — ФИКСИРОВАННЫЙ список новых доков оси r2c (TZ §5.4: «список новых текстов
# фиксируется до прогона»). Источник: gutenberg:mirror.csclub.uwaterloo.ca/1342 —
# эссе о Джейн Остин / литературная критика (public domain), 40 параграфов ≥400 символов,
# порядок deterministic. (Внешнее ревью 30.11 N6: старая подпись «Moby-Dick» неверна —
# тексты — критика о Остин, проверено по содержимому: Austen×28, Ahab/Melville×0.)
# ВСТРОЕН в стадию, чтобы CPU и Kaggle-запуски видели идентичные тексты (corpus_docs()
# на Kaggle отдаёт wikitext — другой пул; поэтому список не пересчитывается в рантайме).
R2C_DOCS = {
    'gb_0000': '_Walt Whitman has somewhere a fine and just distinction between “loving by allowance” and “loving with personal love.” This distinction applies to books as well as to men and women; and in the case of the not very numerous authors who are the objects of the personal affection, it brings a curious consequence with it. There is much more difference as to their best work than in the case of those others who are loved “by allowance” by convention, and because it is felt to be the right and proper thing to love them. And in the sect--fairly large and yet unusually choice--of Austenians or Janites, there would probably be found partisans of the claim to primacy of almost every one of the novels. To some the delightful freshness and humour of_ Northanger Abbey, _its completeness, finish, and_ entrain, _obscure the undoubted critical facts that its scale is small, and its scheme, after all, that of burlesque or parody, a kind in which the first rank is reached with difficulty._ Persuasion, _relatively faint in tone, and not enthralling in interest, has devotees who exalt above all the others its exquisite delicacy and keeping. The catastrophe of_ Mansfield Park _is admittedly theatrical, the hero and heroine are insipid, and the author has almost wickedly destroyed all romantic interest by expressly admitting that Edmund only took Fanny because Mary shocked him, and that Fanny might very likely have taken Crawford if he had been a little more assiduous; yet the matchless rehearsal-scenes and the characters of Mrs. Norris and others have secured, I believe, a considerable party for it._ Sense and Sensibility _has perhaps the fewest out-and-out admirers; but it does not want them._',
    'gb_0001': '_I suppose, however, that the majority of at least competent votes would, all things considered, be divided between_ Emma _and the present book; and perhaps the vulgar verdict (if indeed a fondness for Miss Austen be not of itself a patent of exemption from any possible charge of vulgarity) would go for_ Emma. _It is the larger, the more varied, the more popular; the author had by the time of its composition seen rather more of the world, and had improved her general, though not her most peculiar and characteristic dialogue; such figures as Miss Bates, as the Eltons, cannot but unite the suffrages of everybody. On the other hand, I, for my part, declare for_ Pride and Prejudice _unhesitatingly. It seems to me the most perfect, the most characteristic, the most eminently quintessential of its author’s works; and for this contention in such narrow space as is permitted to me, I propose here to show cause._',
    'gb_0002': '_In the first place, the book (it may be barely necessary to remind the reader) was in its first shape written very early, somewhere about 1796, when Miss Austen was barely twenty-one; though it was revised and finished at Chawton some fifteen years later, and was not published till 1813, only four years before her death. I do not know whether, in this combination of the fresh and vigorous projection of youth, and the critical revision of middle life, there may be traced the distinct superiority in point of construction, which, as it seems to me, it possesses over all the others. The plot, though not elaborate, is almost regular enough for Fielding; hardly a character, hardly an incident could be retrenched without loss to the story. The elopement of Lydia and Wickham is not, like that of Crawford and Mrs. Rushworth, a_ coup de théâtre; _it connects itself in the strictest way with the course of the story earlier, and brings about the denouement with complete propriety. All the minor passages--the loves of Jane and Bingley, the advent of Mr. Collins, the visit to Hunsford, the Derbyshire tour--fit in after the same unostentatious, but masterly fashion. There is no attempt at the hide-and-seek, in-and-out business, which in the transactions between Frank Churchill and Jane Fairfax contributes no doubt a good deal to the intrigue of_ Emma, _but contributes it in a fashion which I do not think the best feature of that otherwise admirable book. Although Miss Austen always liked something of the misunderstanding kind, which afforded her opportunities for the display of the peculiar and incomparable talent to be noticed presently, she has been satisfied here with the perfectly natural occasions provided by the false account of Darcy’s conduct given by Wickham, and by the awkwardness (arising with equal naturalness) from the gradual transformation of Elizabeth’s own feelings from positive aversion to actual love. I do not know whether the all-grasping hand of the playwright has ever been laid upon_ Pride and Prejudice; _and I dare say that, if it were, the situations would prove not startling or garish enough for the footlights, the character-scheme too subtle and delicate for pit and gallery. But if the attempt were made, it would certainly not be hampered by any of those loosenesses of construction, which, sometimes disguised by the conveniences of which the novelist can avail himself, appear at once on the stage._',
    'gb_0003': '_I think, however, though the thought will doubtless seem heretical to more than one school of critics, that construction is not the highest merit, the choicest gift, of the novelist. It sets off his other gifts and graces most advantageously to the critical eye; and the want of it will sometimes mar those graces--appreciably, though not quite consciously--to eyes by no means ultra-critical. But a very badly-built novel which excelled in pathetic or humorous character, or which displayed consummate command of dialogue--perhaps the rarest of all faculties--would be an infinitely better thing than a faultless plot acted and told by puppets with pebbles in their mouths. And despite the ability which Miss Austen has shown in working out the story, I for one should put_ Pride and Prejudice _far lower if it did not contain what seem to me the very masterpieces of Miss Austen’s humour and of her faculty of character-creation--masterpieces who may indeed admit John Thorpe, the Eltons, Mrs. Norris, and one or two others to their company, but who, in one instance certainly, and perhaps in others, are still superior to them._',
    'gb_0004': '_The characteristics of Miss Austen’s humour are so subtle and delicate that they are, perhaps, at all times easier to apprehend than to express, and at any particular time likely to be differently apprehended by different persons. To me this humour seems to possess a greater affinity, on the whole, to that of Addison than to any other of the numerous species of this great British genus. The differences of scheme, of time, of subject, of literary convention, are, of course, obvious enough; the difference of sex does not, perhaps, count for much, for there was a distinctly feminine element in “Mr. Spectator,” and in Jane Austen’s genius there was, though nothing mannish, much that was masculine. But the likeness of quality consists in a great number of common subdivisions of quality--demureness, extreme minuteness of touch, avoidance of loud tones and glaring effects. Also there is in both a certain not inhuman or unamiable cruelty. It is the custom with those who judge grossly to contrast the good nature of Addison with the savagery of Swift, the mildness of Miss Austen with the boisterousness of Fielding and Smollett, even with the ferocious practical jokes that her immediate predecessor, Miss Burney, allowed without very much protest. Yet, both in Mr. Addison and in Miss Austen there is, though a restrained and well-mannered, an insatiable and ruthless delight in roasting and cutting up a fool. A man in the early eighteenth century, of course, could push this taste further than a lady in the early nineteenth; and no doubt Miss Austen’s principles, as well as her heart, would have shrunk from such things as the letter from the unfortunate husband in the_ Spectator, _who describes, with all the gusto and all the innocence in the world, how his wife and his friend induce him to play at blind-man’s-buff. But another_ Spectator _letter--that of the damsel of fourteen who wishes to marry Mr. Shapely, and assures her selected Mentor that “he admires your_ Spectators _mightily”--might have been written by a rather more ladylike and intelligent Lydia Bennet in the days of Lydia’s great-grandmother; while, on the other hand, some (I think unreasonably) have found “cynicism” in touches of Miss Austen’s own, such as her satire of Mrs. Musgrove’s self-deceiving regrets over her son. But this word “cynical” is one of the most misused in the English language, especially when, by a glaring and gratuitous falsification of its original sense, it is applied, not to rough and snarling invective, but to gentle and oblique satire. If cynicism means the perception of “the other side,” the sense of “the accepted hells beneath,” the consciousness that motives are nearly always mixed, and that to seem is not identical with to be--if this be cynicism, then every man and woman who is not a fool, who does not care to live in a fool’s paradise, who has knowledge of nature and the world and life, is a cynic. And in that sense Miss Austen certainly was one. She may even have been one in the further sense that, like her own Mr. Bennet, she took an epicurean delight in dissecting, in displaying, in setting at work her fools and her mean persons. I think she did take this delight, and I do not think at all the worse of her for it as a woman, while she was immensely the better for it as an artist._',
    'gb_0005': '_In respect of her art generally, Mr. Goldwin Smith has truly observed that “metaphor has been exhausted in depicting the perfection of it, combined with the narrowness of her field;” and he has justly added that we need not go beyond her own comparison to the art of a miniature painter. To make this latter observation quite exact we must not use the term miniature in its restricted sense, and must think rather of Memling at one end of the history of painting and Meissonier at the other, than of Cosway or any of his kind. And I am not so certain that I should myself use the word “narrow” in connection with her. If her world is a microcosm, the cosmic quality of it is at least as eminent as the littleness. She does not touch what she did not feel herself called to paint; I am not so sure that she could not have painted what she did not feel herself called to touch. It is at least remarkable that in two very short periods of writing--one of about three years, and another of not much more than five--she executed six capital works, and has not left a single failure. It is possible that the romantic paste in her composition was defective: we must always remember that hardly anybody born in her decade--that of the eighteenth-century seventies--independently exhibited the full romantic quality. Even Scott required hill and mountain and ballad, even Coleridge metaphysics and German to enable them to chip the classical shell. Miss Austen was an English girl, brought up in a country retirement, at the time when ladies went back into the house if there was a white frost which might pierce their kid shoes, when a sudden cold was the subject of the gravest fears, when their studies, their ways, their conduct were subject to all those fantastic limits and restrictions against which Mary Wollstonecraft protested with better general sense than particular taste or judgment. Miss Austen, too, drew back when the white frost touched her shoes; but I think she would have made a pretty good journey even in a black one._',
    'gb_0006': '_For if her knowledge was not very extended, she knew two things which only genius knows. The one was humanity, and the other was art. On the first head she could not make a mistake; her men, though limited, are true, and her women are, in the old sense, “absolute.” As to art, if she has never tried idealism, her realism is real to a degree which makes the false realism of our own day look merely dead-alive. Take almost any Frenchman, except the late M. de Maupassant, and watch him laboriously piling up strokes in the hope of giving a complete impression. You get none; you are lucky if, discarding two-thirds of what he gives, you can shape a real impression out of the rest. But with Miss Austen the myriad, trivial, unforced strokes build up the picture like magic. Nothing is false; nothing is superfluous. When (to take the present book only) Mr. Collins changed his mind from Jane to Elizabeth “while Mrs. Bennet was stirring the fire” (and we know_ how _Mrs. Bennet would have stirred the fire), when Mr. Darcy “brought his coffee-cup back_ himself,” _the touch in each case is like that of Swift--“taller by the breadth of my nail”--which impressed the half-reluctant Thackeray with just and outspoken admiration. Indeed, fantastic as it may seem, I should put Miss Austen as near to Swift in some ways, as I have put her to Addison in others._',
    'gb_0007': '_This Swiftian quality appears in the present novel as it appears nowhere else in the character of the immortal, the ineffable Mr. Collins. Mr. Collins is really_ great; _far greater than anything Addison ever did, almost great enough for Fielding or for Swift himself. It has been said that no one ever was like him. But in the first place,_ he _was like him; he is there--alive, imperishable, more real than hundreds of prime ministers and archbishops, of “metals, semi-metals, and distinguished philosophers.” In the second place, it is rash, I think, to conclude that an actual Mr. Collins was impossible or non-existent at the end of the eighteenth century. It is very interesting that we possess, in this same gallery, what may be called a spoiled first draught, or an unsuccessful study of him, in John Dashwood. The formality, the under-breeding, the meanness, are there; but the portrait is only half alive, and is felt to be even a little unnatural. Mr. Collins is perfectly natural, and perfectly alive. In fact, for all the “miniature,” there is something gigantic in the way in which a certain side, and more than one, of humanity, and especially eighteenth-century humanity, its Philistinism, its well-meaning but hide-bound morality, its formal pettiness, its grovelling respect for rank, its materialism, its selfishness, receives exhibition. I will not admit that one speech or one action of this inestimable man is incapable of being reconciled with reality, and I should not wonder if many of these words and actions are historically true._',
    'gb_0008': '_But the greatness of Mr. Collins could not have been so satisfactorily exhibited if his creatress had not adjusted so artfully to him the figures of Mr. Bennet and of Lady Catherine de Bourgh. The latter, like Mr. Collins himself, has been charged with exaggeration. There is, perhaps, a very faint shade of colour for the charge; but it seems to me very faint indeed. Even now I do not think that it would be impossible to find persons, especially female persons, not necessarily of noble birth, as overbearing, as self-centred, as neglectful of good manners, as Lady Catherine. A hundred years ago, an earl’s daughter, the Lady Powerful (if not exactly Bountiful) of an out-of-the-way country parish, rich, long out of marital authority, and so forth, had opportunities of developing these agreeable characteristics which seldom present themselves now. As for Mr. Bennet, Miss Austen, and Mr. Darcy, and even Miss Elizabeth herself, were, I am inclined to think, rather hard on him for the “impropriety” of his conduct. His wife was evidently, and must always have been, a quite irreclaimable fool; and unless he had shot her or himself there was no way out of it for a man of sense and spirit but the ironic. From no other point of view is he open to any reproach, except for an excusable and not unnatural helplessness at the crisis of the elopement, and his utterances are the most acutely delightful in the consciously humorous kind--in the kind that we laugh with, not at--that even Miss Austen has put into the mouth of any of her characters. It is difficult to know whether he is most agreeable when talking to his wife, or when putting Mr. Collins through his paces; but the general sense of the world has probably been right in preferring to the first rank his consolation to the former when she maunders over the entail, “My dear, do not give way to such gloomy thoughts. Let us hope for better things. Let us flatter ourselves that_ I _may be the survivor;” and his inquiry to his colossal cousin as to the compliments which Mr. Collins has just related as made by himself to Lady Catherine, “May I ask whether these pleasing attentions proceed from the impulse of the moment, or are the result of previous study?” These are the things which give Miss Austen’s readers the pleasant shocks, the delightful thrills, which are felt by the readers of Swift, of Fielding, and we may here add, of Thackeray, as they are felt by the readers of no other English author of fiction outside of these four._',
    'gb_0009': '_The goodness of the minor characters in_ Pride and Prejudice _has been already alluded to, and it makes a detailed dwelling on their beauties difficult in any space, and impossible in this. Mrs. Bennet we have glanced at, and it is not easy to say whether she is more exquisitely amusing or more horribly true. Much the same may be said of Kitty and Lydia; but it is not every author, even of genius, who would have differentiated with such unerring skill the effects of folly and vulgarity of intellect and disposition working upon the common weaknesses of woman at such different ages. With Mary, Miss Austen has taken rather less pains, though she has been even more unkind to her; not merely in the text, but, as we learn from those interesting traditional appendices which Mr. Austen Leigh has given us, in dooming her privately to marry “one of Mr. Philips’s clerks.” The habits of first copying and then retailing moral sentiments, of playing and singing too long in public, are, no doubt, grievous and criminal; but perhaps poor Mary was rather the scapegoat of the sins of blue stockings in that Fordyce-belectured generation. It is at any rate difficult not to extend to her a share of the respect and affection (affection and respect of a peculiar kind; doubtless), with which one regards Mr. Collins, when she draws the moral of Lydia’s fall. I sometimes wish that the exigencies of the story had permitted Miss Austen to unite these personages, and thus at once achieve a notable mating and soothe poor Mrs. Bennet’s anguish over the entail._',
    'gb_0010': '_The Bingleys and the Gardiners and the Lucases, Miss Darcy and Miss de Bourgh, Jane, Wickham, and the rest, must pass without special comment, further than the remark that Charlotte Lucas (her egregious papa, though delightful, is just a little on the thither side of the line between comedy and farce) is a wonderfully clever study in drab of one kind, and that Wickham (though something of Miss Austen’s hesitation of touch in dealing with young men appears) is a not much less notable sketch in drab of another. Only genius could have made Charlotte what she is, yet not disagreeable; Wickham what he is, without investing him either with a cheap Don Juanish attractiveness or a disgusting rascality. But the hero and the heroine are not tints to be dismissed._',
    'gb_0011': '_Darcy has always seemed to me by far the best and most interesting of Miss Austen’s heroes; the only possible competitor being Henry Tilney, whose part is so slight and simple that it hardly enters into comparison. It has sometimes, I believe, been urged that his pride is unnatural at first in its expression and later in its yielding, while his falling in love at all is not extremely probable. Here again I cannot go with the objectors. Darcy’s own account of the way in which his pride had been pampered, is perfectly rational and sufficient; and nothing could be, psychologically speaking, a_ causa verior _for its sudden restoration to healthy conditions than the shock of Elizabeth’s scornful refusal acting on a nature_ ex hypothesi _generous. Nothing in even our author is finer and more delicately touched than the change of his demeanour at the sudden meeting in the grounds of Pemberley. Had he been a bad prig or a bad coxcomb, he might have been still smarting under his rejection, or suspicious that the girl had come husband-hunting. His being neither is exactly consistent with the probable feelings of a man spoilt in the common sense, but not really injured in disposition, and thoroughly in love. As for his being in love, Elizabeth has given as just an exposition of the causes of that phenomenon as Darcy has of the conditions of his unregenerate state, only she has of course not counted in what was due to her own personal charm._',
    'gb_0012': '_The secret of that charm many men and not a few women, from Miss Austen herself downwards, have felt, and like most charms it is a thing rather to be felt than to be explained. Elizabeth of course belongs to the_ allegro _or_ allegra _division of the army of Venus. Miss Austen was always provokingly chary of description in regard to her beauties; and except the fine eyes, and a hint or two that she had at any rate sometimes a bright complexion, and was not very tall, we hear nothing about her looks. But her chief difference from other heroines of the lively type seems to lie first in her being distinctly clever--almost strong-minded, in the better sense of that objectionable word--and secondly in her being entirely destitute of ill-nature for all her propensity to tease and the sharpness of her tongue. Elizabeth can give at least as good as she gets when she is attacked; but she never “scratches,” and she never attacks first. Some of the merest obsoletenesses of phrase and manner give one or two of her early speeches a slight pertness, but that is nothing, and when she comes to serious business, as in the great proposal scene with Darcy (which is, as it should be, the climax of the interest of the book), and in the final ladies’ battle with Lady Catherine, she is unexceptionable. Then too she is a perfectly natural girl. She does not disguise from herself or anybody that she resents Darcy’s first ill-mannered personality with as personal a feeling. (By the way, the reproach that the ill-manners of this speech are overdone is certainly unjust; for things of the same kind, expressed no doubt less stiltedly but more coarsely, might have been heard in more than one ball-room during this very year from persons who ought to have been no worse bred than Darcy.) And she lets the injury done to Jane and the contempt shown to the rest of her family aggravate this resentment in the healthiest way in the world._',
    'gb_0013': '_Still, all this does not explain her charm, which, taking beauty as a common form of all heroines, may perhaps consist in the addition to her playfulness, her wit, her affectionate and natural disposition, of a certain fearlessness very uncommon in heroines of her type and age. Nearly all of them would have been in speechless awe of the magnificent Darcy; nearly all of them would have palpitated and fluttered at the idea of proposals, even naughty ones, from the fascinating Wickham. Elizabeth, with nothing offensive, nothing_ viraginous, _nothing of the “New Woman” about her, has by nature what the best modern (not “new”) women have by education and experience, a perfect freedom from the idea that all men may bully her if they choose, and that most will away with her if they can. Though not in the least “impudent and mannish grown,” she has no mere sensibility, no nasty niceness about her. The form of passion common and likely to seem natural in Miss Austen’s day was so invariably connected with the display of one or the other, or both of these qualities, that she has not made Elizabeth outwardly passionate. But I, at least, have not the slightest doubt that she would have married Darcy just as willingly without Pemberley as with it, and anybody who can read between lines will not find the lovers’ conversations in the final chapters so frigid as they might have looked to the Della Cruscans of their own day, and perhaps do look to the Della Cruscans of this._',
    'gb_0014': '_And, after all, what is the good of seeking for the reason of charm?--it is there. There were better sense in the sad mechanic exercise of determining the reason of its absence where it is not. In the novels of the last hundred years there are vast numbers of young ladies with whom it might be a pleasure to fall in love; there are at least five with whom, as it seems to me, no man of taste and spirit can help doing so. Their names are, in chronological order, Elizabeth Bennet, Diana Vernon, Argemone Lavington, Beatrix Esmond, and Barbara Grant. I should have been most in love with Beatrix and Argemone; I should, I think, for mere occasional companionship, have preferred Diana and Barbara. But to live with and to marry, I do not know that any one of the four can come into competition with Elizabeth._',
    'gb_0015': 'Mr. Bennet was so odd a mixture of quick parts, sarcastic humour, reserve, and caprice, that the experience of three-and-twenty years had been insufficient to make his wife understand his character. _Her_ mind was less difficult to develope. She was a woman of mean understanding, little information, and uncertain temper. When she was discontented, she fancied herself nervous. The business of her life was to get her daughters married: its solace was visiting and news.',
    'gb_0016': '“What an excellent father you have, girls,” said she, when the door was shut. “I do not know how you will ever make him amends for his kindness; or me either, for that matter. At our time of life, it is not so pleasant, I can tell you, to be making new acquaintances every day; but for your sakes we would do anything. Lydia, my love, though you _are_ the youngest, I dare say Mr. Bingley will dance with you at the next ball.”',
    'gb_0017': 'Not all that Mrs. Bennet, however, with the assistance of her five daughters, could ask on the subject, was sufficient to draw from her husband any satisfactory description of Mr. Bingley. They attacked him in various ways, with barefaced questions, ingenious suppositions, and distant surmises; but he eluded the skill of them all; and they were at last obliged to accept the second-hand intelligence of their neighbour, Lady Lucas. Her report was highly favourable. Sir William had been delighted with him. He was quite young, wonderfully handsome, extremely agreeable, and, to crown the whole, he meant to be at the next assembly with a large party. Nothing could be more delightful! To be fond of dancing was a certain step towards falling in love; and very lively hopes of Mr. Bingley’s heart were entertained.',
    'gb_0018': 'An invitation to dinner was soon afterwards despatched; and already had Mrs. Bennet planned the courses that were to do credit to her housekeeping, when an answer arrived which deferred it all. Mr. Bingley was obliged to be in town the following day, and consequently unable to accept the honour of their invitation, etc. Mrs. Bennet was quite disconcerted. She could not imagine what business he could have in town so soon after his arrival in Hertfordshire; and she began to fear that he might always be flying about from one place to another, and never settled at Netherfield as he ought to be. Lady Lucas quieted her fears a little by starting the idea of his',
    'gb_0019': 'being gone to London only to get a large party for the ball; and a report soon followed that Mr. Bingley was to bring twelve ladies and seven gentlemen with him to the assembly. The girls grieved over such a number of ladies; but were comforted the day before the ball by hearing that, instead of twelve, he had brought only six with him from London, his five sisters and a cousin. And when the party entered the assembly-room, it consisted of only five altogether: Mr. Bingley, his two sisters, the husband of the eldest, and another young man.',
    'gb_0020': 'Mr. Bingley was good-looking and gentlemanlike: he had a pleasant countenance, and easy, unaffected manners. His sisters were fine women, with an air of decided fashion. His brother-in-law, Mr. Hurst, merely looked the gentleman; but his friend Mr. Darcy soon drew the attention of the room by his fine, tall person, handsome features, noble mien, and the report, which was in general circulation within five minutes after his entrance, of his having ten thousand a year. The gentlemen pronounced him to be a fine figure of a man, the ladies declared he was much handsomer than Mr. Bingley, and he was looked at with great admiration for about half the evening, till his manners gave a disgust which turned the tide of his popularity; for he was discovered to be proud, to be above his company, and above being pleased; and not all his large estate in Derbyshire could save him from having a most forbidding, disagreeable countenance, and being unworthy to be compared with his friend.',
    'gb_0021': 'Mr. Bingley had soon made himself acquainted with all the principal people in the room: he was lively and unreserved, danced every dance, was angry that the ball closed so early, and talked of giving one himself at Netherfield. Such amiable qualities must speak for themselves. What a contrast between him and his friend! Mr. Darcy danced only once with Mrs. Hurst and once with Miss Bingley, declined being introduced to any other lady, and spent the rest of the evening in walking about the room, speaking occasionally to one of his own party. His character was decided. He was the proudest, most disagreeable man in the world, and everybody hoped that he would never come there again. Amongst the most violent against him was Mrs. Bennet, whose dislike of his general behaviour was sharpened into particular resentment by his having slighted one of her daughters.',
    'gb_0022': 'The evening altogether passed off pleasantly to the whole family. Mrs. Bennet had seen her eldest daughter much admired by the Netherfield party. Mr. Bingley had danced with her twice, and she had been distinguished by his sisters. Jane was as much gratified by this as her mother could be, though in a quieter way. Elizabeth felt Jane’s pleasure. Mary had heard herself mentioned to Miss Bingley as the most accomplished girl in the neighbourhood; and Catherine and Lydia had been fortunate enough to be never without partners, which was all that they had yet learnt to care for at a ball. They returned, therefore, in good spirits to Longbourn, the village where they lived, and of which they were the principal inhabitants. They found Mr. Bennet still up. With a book, he was regardless of time; and on the present occasion he had a good deal of curiosity as to the event of an evening which had raised such splendid expectations. He had rather hoped that all his wife’s views on the stranger would be disappointed; but he soon found that he had a very different story to hear.',
    'gb_0023': '“Oh, my dear Mr. Bennet,” as she entered the room, “we have had a most delightful evening, a most excellent ball. I wish you had been there. Jane was so admired, nothing could be like it. Everybody said how well she looked; and Mr. Bingley thought her quite beautiful, and danced with her twice. Only think of _that_, my dear: he actually danced with her twice; and she was the only creature in the room that he asked a second time. First of all, he asked Miss Lucas. I was so vexed to see him stand up with her; but, however, he did not admire her at all; indeed, nobody can, you know; and he seemed quite struck with Jane as she was going down the dance. So he inquired who she was, and got introduced, and asked her for the two next. Then, the two third he danced with Miss King, and the two fourth with Maria Lucas, and the two fifth with Jane again, and the two sixth with Lizzy, and the _Boulanger_----”',
    'gb_0024': '“But I can assure you,” she added, “that Lizzy does not lose much by not suiting _his_ fancy; for he is a most disagreeable, horrid man, not at all worth pleasing. So high and so conceited, that there was no enduring him! He walked here, and he walked there, fancying himself so very great! Not handsome enough to dance with! I wish you had been there, my dear, to have given him one of your set-downs. I quite detest the man.”',
    'gb_0025': '“Did not you? _I_ did for you. But that is one great difference between us. Compliments always take _you_ by surprise, and _me_ never. What could be more natural than his asking you again? He could not help seeing that you were about five times as pretty as every other woman in the room. No thanks to his gallantry for that. Well, he certainly is very agreeable, and I give you leave to like him. You have liked many a stupider person.”',
    'gb_0026': '“I know you do: and it is _that_ which makes the wonder. With _your_ good sense, to be so honestly blind to the follies and nonsense of others! Affectation of candour is common enough; one meets with it everywhere. But to be candid without ostentation or design,--to take the good of everybody’s character and make it still better, and say nothing of the bad,--belongs to you alone. And so, you like this man’s sisters, too, do you? Their manners are not equal to his.”',
    'gb_0027': 'Elizabeth listened in silence, but was not convinced: their behaviour at the assembly had not been calculated to please in general; and with more quickness of observation and less pliancy of temper than her sister, and with a judgment, too, unassailed by any attention to herself, she was very little disposed to approve them. They were, in fact, very fine ladies; not deficient in good-humour when they were pleased, nor in the power of being agreeable where they chose it; but proud and conceited. They were rather handsome; had been educated in one of the first private seminaries in town; had a fortune of twenty thousand pounds; were in the habit of spending more than they ought, and of associating with people of rank; and were, therefore, in every respect entitled to think well of themselves and meanly of others. They were of a respectable family in the north of England; a circumstance more deeply impressed on their memories than that their brother’s fortune and their own had been acquired by trade.',
    'gb_0028': 'Mr. Bingley inherited property to the amount of nearly a hundred thousand pounds from his father, who had intended to purchase an estate, but did not live to do it. Mr. Bingley intended it likewise, and sometimes made choice of his county; but, as he was now provided with a good house and the liberty of a manor, it was doubtful to many of those who best knew the easiness of his temper, whether he might not spend the remainder of his days at Netherfield, and leave the next generation to purchase.',
    'gb_0029': 'His sisters were very anxious for his having an estate of his own; but though he was now established only as a tenant, Miss Bingley was by no means unwilling to preside at his table; nor was Mrs. Hurst, who had married a man of more fashion than fortune, less disposed to consider his house as her home when it suited her. Mr. Bingley had not been of age two years when he was tempted, by an accidental recommendation, to look at Netherfield House. He did look at it, and into it, for half an hour; was pleased with the situation and the principal rooms, satisfied with what the owner said in its praise, and took it immediately.',
    'gb_0030': 'Between him and Darcy there was a very steady friendship, in spite of a great opposition of character. Bingley was endeared to Darcy by the easiness, openness, and ductility of his temper, though no disposition could offer a greater contrast to his own, and though with his own he never appeared dissatisfied. On the strength of Darcy’s regard, Bingley had the firmest reliance, and of his judgment the highest opinion. In understanding, Darcy was the superior. Bingley was by no means deficient; but Darcy was clever. He was at the same time haughty, reserved, and fastidious; and his manners, though well bred, were not inviting. In that respect his friend had greatly the advantage. Bingley was sure of being liked wherever he appeared; Darcy was continually giving offence.',
    'gb_0031': 'The manner in which they spoke of the Meryton assembly was sufficiently characteristic. Bingley had never met with pleasanter people or prettier girls in his life; everybody had been most kind and attentive to him; there had been no formality, no stiffness; he had soon felt acquainted with all the room; and as to Miss Bennet, he could not conceive an angel more beautiful. Darcy, on the contrary, had seen a collection of people in whom there was little beauty and no fashion, for none of whom he had felt the smallest interest, and from none received either attention or pleasure. Miss Bennet he acknowledged to be pretty; but she smiled too much.',
    'gb_0032': 'Within a short walk of Longbourn lived a family with whom the Bennets were particularly intimate. Sir William Lucas had been formerly in trade in Meryton, where he had made a tolerable fortune, and risen to the honour of knighthood by an address to the king during his mayoralty. The distinction had, perhaps, been felt too strongly. It had given him a disgust to his business and to his residence in a small market town; and, quitting them both, he had removed with his family to a house about a mile from Meryton, denominated from that period Lucas Lodge; where he could think with pleasure of his own importance, and, unshackled by business, occupy himself solely in being civil to all the world. For, though elated by his rank, it did not render him supercilious; on the contrary, he was all attention to everybody. By nature inoffensive, friendly, and obliging, his presentation at St. James’s had made him courteous.',
    'gb_0033': '“Perhaps you mean what I overheard between him and Mr. Robinson: did not I mention it to you? Mr. Robinson’s asking him how he liked our Meryton assemblies, and whether he did not think there were a great many pretty women in the room, and _which_ he thought the prettiest? and his answering immediately to the last question, ‘Oh, the eldest Miss Bennet, beyond a doubt: there cannot be two opinions on that point.’”',
    'gb_0034': '“Pride,” observed Mary, who piqued herself upon the solidity of her reflections, “is a very common failing, I believe. By all that I have ever read, I am convinced that it is very common indeed; that human nature is particularly prone to it, and that there are very few of us who do not cherish a feeling of self-complacency on the score of some quality or other, real or imaginary. Vanity and pride are different things, though the words are often used synonymously. A person may be proud without being vain. Pride relates more to our opinion of ourselves; vanity to what we would have others think of us.”',
    'gb_0035': 'The ladies of Longbourn soon waited on those of Netherfield. The visit was returned in due form. Miss Bennet’s pleasing manners grew on the good-will of Mrs. Hurst and Miss Bingley; and though the mother was found to be intolerable, and the younger sisters not worth speaking to, a wish of being better acquainted with _them_ was expressed towards the two eldest. By Jane this attention was received with the greatest pleasure; but Elizabeth still saw superciliousness in their treatment of everybody, hardly excepting even her sister, and could not like them; though their kindness to Jane, such as it was, had a value, as arising, in all probability, from the influence of their brother’s admiration. It was generally evident, whenever they met, that he _did_ admire her; and to _her_ it was equally evident that Jane was yielding to the preference which she had begun to entertain for him from the first, and was in a way to be very much in love; but she considered with pleasure that it was not likely to be discovered by the world in general, since Jane united with great strength of feeling, a composure of temper and an uniform cheerfulness of manner, which would guard her from the suspicions of the impertinent. She mentioned this to her friend, Miss Lucas.',
    'gb_0036': '“It may, perhaps, be pleasant,” replied Charlotte, “to be able to impose on the public in such a case; but it is sometimes a disadvantage to be so very guarded. If a woman conceals her affection with the same skill from the object of it, she may lose the opportunity of fixing him; and it will then be but poor consolation to believe the world equally in the dark. There is so much of gratitude or vanity in almost every attachment, that it is not safe to leave any to itself. We can all _begin_ freely--a slight preference is natural enough; but there are very few of us who have heart enough to be really in love without encouragement. In nine cases out of ten, a woman had better show _more_ affection than she feels. Bingley likes your sister undoubtedly; but he may never do more than like her, if she does not help him on.”',
    'gb_0037': '“Perhaps he must, if he sees enough of her. But though Bingley and Jane meet tolerably often, it is never for many hours together; and as they always see each other in large mixed parties, it is impossible that every moment should be employed in conversing together. Jane should therefore make the most of every half hour in which she can command his attention. When she is secure of him, there will be leisure for falling in love as much as she chooses.”',
    'gb_0038': '“Your plan is a good one,” replied Elizabeth, “where nothing is in question but the desire of being well married; and if I were determined to get a rich husband, or any husband, I dare say I should adopt it. But these are not Jane’s feelings; she is not acting by design. As yet she cannot even be certain of the degree of her own regard, nor of its reasonableness. She has known him only a fortnight. She danced four dances with him at Meryton; she saw him one morning at his own house, and has since dined in company with him four times. This is not quite enough to make her understand his character.”',
    'gb_0039': '“Well,” said Charlotte, “I wish Jane success with all my heart; and if she were married to him to-morrow, I should think she had as good a chance of happiness as if she were to be studying his character for a twelvemonth. Happiness in marriage is entirely a matter of chance. If the dispositions of the parties are ever so well known to each other, or ever so similar beforehand, it does not advance their felicity in the least. They always continue to grow sufficiently unlike afterwards to have their share of vexation; and it is better to know as little as possible of the defects of the person with whom you are to pass your life.”',
}

_STATE_R2C = {"mode": "identity", "plan": None, "carrier": None, "ms": 0.0, "check_ms": True}


def _r2c_perm_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """Механизм р2c.3 (30.11, после внешнего ревью r1): p = softmax(qk*scale + mask) ПО СЛОЮ,
    перестановка КЛЮЧЕЙ внутри носителя строки: p_new[i, j] = p[i, plan[i, j]] (gather по dim 3).
    Мультимножество весов строки на носителе — строго тождественно (TZ §2.2 «перестановка не
    меняет веса, только спаривание»); вне носителя строго 0. identity-режим не меняет математику
    (замер: H == H_eager битово, 3 модели × fp32 и bf16).
    (Ревизия: в р2c.1/р2c.2 код делал gather по dim 2 (p_new[i,j]=p[plan[i,j],j] — строка-другая
    на том же ключе) — мультимножество строки НЕ сохранялось (dev до 1.0; поймано не-вакуумным
    multiset-контролем 30.11). Пречека и р2c.1/р2c.2 — «dim-2 механизм», не заявленный эстиманд;
    TZ-ревизия TZ_S11_fix_r2c_r2.md фиксирует дефект спеки §2.1.)"""
    scores = torch.matmul(query, key.transpose(2, 3))
    if scaling is not None:
        scores = scores * scaling
    if attention_mask is not None:
        m = attention_mask
        if m.dim() == 2:
            m = m[:, None, None, :]
        scores = scores + m.to(scores.dtype)
    p = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    if _STATE_R2C["mode"] == "perm":
        plan = _STATE_R2C["plan"]
        car = torch.from_numpy(_STATE_R2C["carrier"]).to(p.device)
        T, S = plan.shape
        idx = torch.from_numpy(plan).to(p.device)
        cols = torch.arange(S, device=p.device)[None, :]          # fallback: тождественно по КЛЮЧАМ
        gidx = torch.where(idx >= 0, idx, cols)[None, None].expand(p.shape[0], p.shape[1], T, S)
        p_new = torch.gather(p, 3, gidx) * car[None, None].to(p.dtype)
        if _STATE_R2C["check_ms"]:
            # TZ §2.2: multiset_dev = max_row |sort(p′|carrier) − sort(p|carrier)| — по ВСЕМ
            # строкам с ≥2 слотами. (Внешнее ревью 30.11: замер по строке 0 был вакуумен —
            # носитель строки 0 одноэлементен, план тождественен по построению.)
            dev = 0.0
            for i in range(car.shape[0]):
                keep = car[i]
                if int(keep.sum()) < 2:
                    continue
                a = torch.sort(p[0, 0, i][keep], dim=-1).values.detach().float().cpu().numpy()
                b = torch.sort(p_new[0, 0, i][keep], dim=-1).values.detach().float().cpu().numpy()
                dev = max(dev, float(np.abs(a - b).max()))
            _STATE_R2C["ms"] = max(_STATE_R2C["ms"], dev)
        p = p_new
    out = torch.matmul(p, value)
    return out.transpose(1, 2).contiguous(), None


from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402
ALL_ATTENTION_FUNCTIONS.register("prism_perm", _r2c_perm_attention)


def carrier_allow(T, offsets):
    """Дословно из пречека: offsets — кортеж расстояний или строка "sink4"."""
    allow = np.zeros((T, T), bool)
    if offsets == "sink4":
        for i in range(T):
            if i >= 4 and i - 3 > 0:
                allow[i, 0] = True
                for d in (1, 2, 3):
                    allow[i, i - d] = True
            else:
                for d in range(0, min(4, i + 1)):
                    allow[i, i - d] = True
        return allow
    for i in range(T):
        for d in offsets:
            j = i - d
            if 0 <= j <= i:
                allow[i, j] = True
        if not allow[i].any():
            allow[i, i] = True
    return allow


def perm_plan(allow, rng):
    """Дословно из пречека: plan[i, dst] = src — биекция внутри носителя строки i."""
    T = allow.shape[0]
    plan = -np.ones((T, T), dtype=np.int64)
    for i in range(T):
        slots = np.flatnonzero(allow[i])
        if len(slots) < 2:
            plan[i, slots] = slots
            continue
        plan[i, slots] = rng.permutation(slots)
    return plan


def perm_plan_dose(allow, rng, f):
    """Доза-лестница (TZ §6.2 d): перестановка только на доле f строк носителя.
    f=1.0 — обычный план; f=0.5 — строки с i%2==0; f=0.25 — i%4==0. Детерминированный выбор."""
    if f >= 1.0:
        return perm_plan(allow, rng)
    step = int(round(1.0 / f))
    T = allow.shape[0]
    plan = -np.ones((T, T), dtype=np.int64)
    for i in range(T):
        if i % step != 0:
            continue
        slots = np.flatnonzero(allow[i])
        if len(slots) < 2:
            plan[i, slots] = slots
            continue
        plan[i, slots] = rng.permutation(slots)
    return plan


def fwd_r2c(model, ids, allow, mid, mode, plan=None, dev="cpu"):
    """forward через prism_perm (STATE записан ДО forward); возвращает H[mid] [T,D].

    Самоизолирован: после forward ВЕРНЯЕТ предыдущий _attn_implementation — иначе r1-
    форварды следующих доков идут через perm-хук со старым планом (смоук-баг 25.11:
    IndexError mask[T_prev] vs [T_cur,T_cur] + заражённые r1-данные)."""
    prev = model.config._attn_implementation
    model.config._attn_implementation = "prism_perm"
    mask = mask_from_allow(allow, model_dtype(model))
    _STATE_R2C["mode"] = mode
    _STATE_R2C["plan"] = plan
    _STATE_R2C["carrier"] = allow
    try:
        H = hidden_ctl(model, ids, None, mask, dev)[0]
    finally:
        model.config._attn_implementation = prev
    return H[mid]


def r2c_doc_pass(model, ids, S_mid, H_win_k4, mid, dev, mdt, dname):
    """Один док r2c-прохода: live-контроли + 4 пары + 3 perm-носителя + контрасты + w_gap.
    S_mid — карта внимания mid-слоя (из base fwd; для w_gap), H_win_k4 — H[mid] окна k=4
    (из r1-плеча win, если док уже прогонялся r1-петлёй; иначе None — win считается здесь)."""
    T = int(len(ids))
    rec = {"T": T}
    t_d = []
    # live 1: identity (полное причинное, prism_perm) vs штатный eager
    _STATE_R2C["check_ms"] = False
    t0 = time.time()
    H_ident = fwd_r2c(model, ids, np.tril(np.ones((T, T), bool)), mid, "identity", None, dev)
    t_d.append(time.time() - t0)
    t0 = time.time()
    H_eager = hidden_ctl(model, ids, None, None, dev)[0][mid]   # fwd_r2c уже вернул eager
    t_d.append(time.time() - t0)
    rec["live_id_eager"] = float(np.abs(H_ident - H_eager).max())
    # TZ §6.2(a): в bf16 гейт (a) — ОТНОСИТЕЛЬНОЕ ≤ 1e-3; масштаб — mean|H_eager| (док-локально)
    rec["live_id_eager_rel"] = float(
        np.abs(H_ident - H_eager).max() / (np.abs(H_eager).mean() + 1e-12))
    _STATE_R2C["check_ms"] = True

    phi_arm = {}
    H_arm = {}
    # win (r2c-описание: окно k=4, φ по i >= 4)
    if H_win_k4 is None:
        t0 = time.time()
        H_arm["win"] = fwd_r2c(model, ids, carrier_allow(T, (0, 1, 2, 3)), mid, "identity", None, dev)
        t_d.append(time.time() - t0)
    else:
        H_arm["win"] = H_win_k4
    phi_arm["win"] = phi_of_hidden(H_arm["win"][4:])["phi"]
    # пары (ось B)
    for arm, (offs, rows0) in ARMS_R2C.items():
        allow = carrier_allow(T, offs)
        t0 = time.time()
        H_arm[arm] = fwd_r2c(model, ids, allow, mid, "identity", None, dev)
        t_d.append(time.time() - t0)
        phi_arm[arm] = phi_of_hidden(H_arm[arm][rows0:])["phi"]
    # perm-носители (ось A): факт + P перестановок; тот же seed и порядок извлечения, что пречек
    perm_rec = {}
    for arm, (offs, rows0, P) in PERM_ARMS.items():
        allow = carrier_allow(T, offs)
        t0 = time.time()
        H_arm[arm] = fwd_r2c(model, ids, allow, mid, "identity", None, dev)
        t_d.append(time.time() - t0)
        act = phi_of_hidden(H_arm[arm][rows0:])["phi"]
        _STATE_R2C["ms"] = 0.0
        t0 = time.time()
        Hp0 = fwd_r2c(model, ids, allow, mid, "perm", perm_plan(allow, np.random.default_rng(0)), dev)
        t_d.append(time.time() - t0)
        rec.setdefault("live_dH_rel", []).append(
            float(np.abs(Hp0 - H_arm[arm]).max() / (np.abs(H_arm[arm]).mean() + 1e-12)))
        rec.setdefault("live_multiset", []).append(_STATE_R2C["ms"])
        rng = np.random.default_rng(_zlib_r2c.crc32(dname.encode()) % (2 ** 31) + SEED_R2C)
        perms = []
        for _ in range(P):
            t0 = time.time()
            Hp = fwd_r2c(model, ids, allow, mid, "perm", perm_plan(allow, rng), dev)
            t_d.append(time.time() - t0)
            perms.append(phi_of_hidden(Hp[rows0:])["phi"])
        perms = [x for x in perms if x is not None]
        mu = float(np.mean(perms))
        sd = float(np.std(perms, ddof=1))
        perm_rec[arm] = {"act": act, "mean_perm": mu, "d": act - mu,
                         "z": (act - mu) / sd if sd > 0 else None,
                         "p": (1 + sum(1 for x in perms if x >= act)) / (len(perms) + 1),
                         "sd_doc": sd, "perms": perms}
        phi_arm[arm] = act
    # контрасты оси B на общих строках (медиана по-доковых разностей — на модели)
    contrast = {}
    for cname, (a, b) in CONTRASTS_R2C.items():
        i0 = max(ARMS_R2C[a][1], ARMS_R2C[b][1])
        pa = phi_of_hidden(H_arm[a][i0:])["phi"]
        pb = phi_of_hidden(H_arm[b][i0:])["phi"]
        contrast[cname] = (pa - pb) if (pa is not None and pb is not None) else None
    # w_gap: разрыв топ-1/топ-2 веса внимания на строках i>=4 (дескриптор структуры весов)
    gaps = []
    for i in range(4, T):
        row = S_mid[i, :i + 1] if S_mid is not None else None
        if row is None:
            continue
        order = np.argsort(row)[::-1]
        if len(order) >= 2 and row[order[0]] > 0:
            gaps.append(float(row[order[0]] - row[order[1]]))
    rec.update({
        "phi": phi_arm, "perm": perm_rec, "contrast": contrast,
        "w_gap": float(np.median(gaps)) if gaps else None,
        "t_per_forward": float(np.median(t_d)) if t_d else None,
    })
    return rec, H_arm


def force_eager(model):
    """output_attentions требует eager: sdpa веса не возвращает (приём из S3)."""
    for setter in ("set_attn_implementation", "set_attn_implementation_internal"):
        if hasattr(model, setter):
            try:
                getattr(model, setter)("eager")
            except Exception:
                pass
    impl = getattr(model.config, "_attn_implementation", "?")
    print(f"  attn_impl={impl}", flush=True)
    return impl


def hidden_attn(model, ids, mask, dev):
    """Скрытые состояния [L+1,T,D] + карты внимания, усреднённые ПО ГОЛОВАМ [T,T] на слой.

    Усреднение по головам идёт по уже нормированным (softmax) весам, т.е. карта остаётся
    стохастической по строке. Память: копия fp32 одной карты [T,T] (~0.4 МБ при T=320),
    поэтому карты хранятся по слою, а по слоям усредняются стримингом (см. mean_maps).
    """
    ids = _as_ids(ids)
    inp = ids.unsqueeze(0).to(dev)
    kw = {"output_hidden_states": True, "output_attentions": True}
    if mask is not None:
        kw["attention_mask"] = mask.to(dev)
        kw["position_ids"] = torch.arange(ids.shape[-1]).unsqueeze(0).to(dev)
    with torch.no_grad():
        o = model(input_ids=inp, **kw)
    sync(dev)
    H = _stack_hidden(o.hidden_states)
    atts = []
    for A in (o.attentions or []):
        atts.append(None if A is None else
                    A[0].float().mean(dim=0).cpu().numpy().astype(np.float32))
        del A
    return H, atts


def mean_maps(atts):
    """Среднее по доступным слоям без хранения стека [L,T,T] (стриминг)."""
    acc, n = None, 0
    for a in atts:
        if a is None:
            continue
        acc = a.copy() if acc is None else (acc + a)
        n += 1
    return (acc / n if n else None), n


def select_topk(S, k, cand=None):
    """allow[i,j]: для запроса i — k самых нагруженных вниманием ключей среди j<=i.

    Построчно (карта строки i — распределение по ключам j<=i). Диагональ j=i ВХОДИТ в
    кандидаты и тратит слот (как в окне: win при k=1 = только собственная позиция).
    cand — маска допустимых колонок (для nosink: cand[0]=False, sink исключается ДО top-k).
    Ничьи (в bf16 их много) разрешаются порядком индекса из argpartition — детерминированно.
    """
    T = S.shape[0]
    allow = np.zeros((T, T), dtype=bool)
    for i in range(T):
        cols = np.arange(i + 1)
        if cand is not None:
            cols = cols[cand[:i + 1]]
        if cols.size == 0:
            cols = np.array([0])            # row 0: единственный доступный ключ — сам токен
        kk = min(k, cols.size)
        order = np.lexsort((cols, -S[i, cols]))   # первично -вес, вторично индекс = tie-break
        allow[i, cols[order[:kk]]] = True
    return allow


def select_window(T, k):
    """k ближайших причинных (ровно семантика phi_lib.window_mask: 0 <= i-j < k)."""
    allow = np.zeros((T, T), dtype=bool)
    for i in range(T):
        allow[i, max(0, i - k + 1):i + 1] = True
    return allow


def select_rand(T, k, rng, within=None):
    """k случайных видимых ключей; within — ограничить пул (rand_in_win: те же k ближайших)."""
    allow = np.zeros((T, T), dtype=bool)
    for i in range(T):
        pool = np.arange(i + 1) if within is None else \
            np.arange(max(0, i - within + 1), i + 1)
        kk = min(k, pool.size)
        allow[i, rng.choice(pool, size=kk, replace=False)] = True
    return allow


def select_shufrows(S, k, rng, cand=None):
    """null по содержанию: строка i берёт top-k по карте ДРУГОЙ строки (перестановка запросов).

    Расстояние-профиль сохраняется в распределении (взяли чужую строку — тот же закон
    дистанций), но соответствие «важность ↔ этот запрос» разрушено. Причинность сохраняется:
    выбор всё равно ограничен j<=i.
    """
    T = S.shape[0]
    perm = rng.permutation(T)
    allow = np.zeros((T, T), dtype=bool)
    for i in range(T):
        cols = np.arange(i + 1)
        if cand is not None:
            cols = cols[cand[:i + 1]]
        if cols.size == 0:
            cols = np.array([0])
        kk = min(k, cols.size)
        order = np.lexsort((cols, -S[perm[i], cols]))   # tie-break тот же, что в select_topk
        allow[i, cols[order[:kk]]] = True
    return allow


def select_win1swap(T, k, rng):
    """Окно k с ОДНОЙ заменой: самый дальний ключ окна -> случайный токен вне окна.

    Мерило чувствительности прибора к составу при почти том же профиле дистанций
    («пол» того, насколько разные маски при равном k вообще сдвигают φ).
    """
    allow = select_window(T, k)
    for i in range(T):
        lo = max(0, i - k + 1)
        outside = np.array([j for j in range(lo) if j <= i], dtype=int)
        if outside.size == 0 or lo >= i:
            continue
        allow[i, lo] = False
        allow[i, rng.choice(outside)] = True
    return allow


def mask_from_allow(allow, dtype):
    """additive-маска finfo.min на запрещённых парах (механизм S2/S7); dtype — dtype модели."""
    T = allow.shape[0]
    m = torch.zeros(1, 1, T, T, dtype=dtype)
    m.masked_fill_(~torch.from_numpy(allow), torch.finfo(dtype).min)
    return m


def median_dist(allow):
    T = allow.shape[0]
    d = [i - j for i in range(T) for j in range(i + 1) if allow[i, j]]
    return float(np.median(d)) if d else None


def overlap_frac(a, b, rows0):
    """|sel(a) ∩ sel(b)| / |sel(b)| по строкам i>=rows0 — мера «плечи это одна маска»."""
    T = a.shape[0]
    vals = [float((a[i] & b[i]).sum()) / float(b[i].sum())
            for i in range(rows0, T) if b[i].any()]
    return float(np.median(vals)) if vals else None


def junk_flags(tok, ids):
    """Токены-«не содержание»: пустые после strip или без единого буквенно-цифрового символа."""
    out = []
    for t in ids:
        try:
            s = tok.decode([int(t)])
        except Exception:
            s = "?"
        s = s.strip()
        out.append(len(s) == 0 or not any(ch.isalnum() for ch in s))
    return np.asarray(out, dtype=bool)


def measure(name, path, dev):
    model, tok = load_model(path)
    try:
        impl = force_eager(model)
        import transformers
        n_layers = len(blocks_of(model))
        mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
        npos = int(getattr(model.config, "n_positions",
                           getattr(model.config, "max_position_embeddings", 10 ** 9)))
        out = {"n_layers": n_layers, "mid_layer": mid, "n_positions": npos, "attn_impl": impl,
               "hf_path": path, "transformers": transformers.__version__, "torch": torch.__version__,
               "dtype": str(model_dtype(model)), "ks": KS, "arms": ARMS, "k_main": K_MAIN,
               "rows0": ROWS0, "sel_rule": "построчно: топ-k по карте строки среди j<=i, диагональ входит",
               "attn_reduce": "среднее по головам после softmax; для all — ещё и по слоям (стриминг)",
               "tie_break": "np.lexsort((cols, -вес)): первично вес, при равенстве — меньший индекс", "base": {}, "arms_med": {},
               "dist_sel": {}, "n_sel": {}, "overlap": {}, "junk_share": {}, "phi_tail": {},
               "desc": {}, "docs": {}}
        mdt = model_dtype(model)
        names = list(TEXTS)
        per_doc = {}
        poisoned = None
        # r2c: пул доков режима и хранилище H[mid] окна k=4 (для r2c-win без лишнего forward)
        r2c_pool = (set(names) if S11_R2C_MODE == "8"
                    else set(list(R2C_DOCS)[: R2C_NMODEL.get(name, 8)]))
        H_win_store = {}
        import zlib
        for di, dname in enumerate(names):
            text = TEXTS[dname]
            if poisoned is not None:
                per_doc[dname] = {"skipped": f"context_poisoned_at={poisoned}"}
                continue
            ids = tokens_of(tok, text, MAXLEN)
            T = len(ids)
            rec = {"n_tokens": int(T), "base": {}, "arms": {}, "dist_sel": {}, "n_sel": {},
                   "overlap": {}, "junk_share": {}, "phi_tail": {}, "desc": {}}
            try:
                H, atts = hidden_attn(model, ids, None, dev)
                if len(atts) != int(H.shape[0]) - 1:
                    raise RuntimeError(f"рассогласование слоёв: attentions={len(atts)}, "
                                       f"hidden_rows={H.shape[0]} (ожидалось atts == rows-1)")
                got = [li for li, a in enumerate(atts) if a is not None]
                if not got:
                    raise RuntimeError("output_attentions вернул пусто (sdpa?): "
                                       f"attn_impl={getattr(model.config, '_attn_implementation', '?')}")
                ai = mid - 1                       # attentions[l] = внимание блока l+1 -> H[l+1]
                if ai not in got:
                    raise RuntimeError(f"нет карт внимания для mid-слоя: mid-1={ai}, есть {got[:4]}...")
                S_mid = atts[ai]
                S_all, n_all = mean_maps(atts)
                S_avg2 = 0.5 * (S_mid + S_all)
                cand_nosink = np.ones(T, dtype=bool)
                cand_nosink[0] = False
                junk = junk_flags(tok, ids)
                rec["mid_attn_index"] = int(ai)
                rec["n_attn_layers"] = int(n_all)
                rec["h_rows"] = int(H.shape[0])
                rec["base"]["phi"] = phi_of_hidden(H[mid])["phi"]
                if T > 1:
                    rec["desc"]["sink_share_mid"] = float(S_mid[1:, 0].mean())
                    rec["desc"]["sink_share_all"] = float(S_all[1:, 0].mean())
                    rows = slice(1, T)
                    rec["desc"]["top1_sink_frac_mid"] = float((S_mid[rows].argmax(axis=1) == 0).mean())
                    rec["desc"]["top1_sink_frac_all"] = float((S_all[rows].argmax(axis=1) == 0).mean())
                plans = {
                    "topk_mid": lambda k: select_topk(S_mid, k),
                    "topk_all": lambda k: select_topk(S_all, k),
                    "topk_avg2": lambda k: select_topk(S_avg2, k),
                    "topk_nosink": lambda k: select_topk(S_all, k, cand_nosink),
                    "win": lambda k: select_window(T, k),
                    "rand": lambda k: select_rand(
                        T, k, np.random.default_rng(SEED + zlib.crc32(dname.encode()) % 100003 + 7919 * k)),
                    "shufrows": lambda k: select_shufrows(
                        S_all, k, np.random.default_rng(SEED + 17 + zlib.crc32(dname.encode()) % 100003
                                                       + 7919 * k), cand_nosink),
                }
                win_k = {k: select_window(T, k) for k in KS}
                for arm in ARMS:
                    rec["arms"][arm] = {}
                    rec["dist_sel"][arm] = {}
                    rec["n_sel"][arm] = {}
                    rec["junk_share"][arm] = {}
                    rec["phi_tail"][arm] = {}
                    rec["overlap"][arm] = {}
                    for k in KS:
                        try:
                            allow = plans[arm](k)
                            assert allow.any(axis=1).all(), f"пустая строка маски {arm}/k={k}"
                            m = mask_from_allow(allow, mdt)
                            Hm, _ = hidden_ctl(model, ids, None, m, dev)
                            if arm == "win" and k == K_MAIN:
                                H_win_store[dname] = Hm[mid]   # для r2c-win (φ по i>=4)
                            rec["arms"][arm][str(k)] = phi_of_hidden(Hm[mid])["phi"]
                            if T - ROWS0 >= 22:
                                rec["phi_tail"][arm][str(k)] = phi_of_hidden(Hm[mid][ROWS0:])["phi"]
                            rec["dist_sel"][arm][str(k)] = median_dist(allow)
                            ns = allow.sum(axis=1)
                            rec["n_sel"][arm][str(k)] = float(ns.mean())
                            # ожидаемое число ключей: min(k,i+1); у nosink sink исключён ДО top-k,
                            # поэтому для i>=1 кандидатов i (а не i+1), для i=0 остаётся только self
                            want = [(1 if i == 0 else min(k, i))
                                    if arm in ("topk_nosink", "shufrows")
                                    else min(k, i + 1) for i in range(T)]
                            rec["n_sel_ok"] = bool(rec.get("n_sel_ok", True)
                                                   and all(int(ns[i]) == want[i] for i in range(T)))
                            sel_mat = allow[ROWS0:]
                            n_pairs = int(sel_mat.sum())
                            rec["junk_share"][arm][str(k)] = (
                                float((sel_mat @ junk.astype(np.float64)).sum() / n_pairs)
                                if n_pairs else None)
                            rec["overlap"][arm][str(k)] = overlap_frac(allow, win_k[k], ROWS0)
                            del m, Hm
                        except Exception as e:
                            rec["arms"][arm][str(k)] = None
                            rec.setdefault("err", {})[f"{arm}_k{k}"] = f"{type(e).__name__}: {e}"
                            traceback.print_exc()      # иначе от бага остаётся одно имя типа
                            if is_cuda_err(e):
                                poisoned = f"{dname}/{arm}_k{k}"
                                break
                    if poisoned is not None:
                        break
                # второй жребий rand при k=4: разброс одного draw, а не новый контраст
                if poisoned is None and T:
                    try:
                        allow2 = select_rand(T, RAND2_K, np.random.default_rng(
                            SEED + 777 + zlib.crc32(dname.encode()) % 100003))
                        m2 = mask_from_allow(allow2, mdt)
                        H2, _ = hidden_ctl(model, ids, None, m2, dev)
                        rec["rand2_phi"] = phi_of_hidden(H2[mid])["phi"]
                        del m2, H2
                    except Exception as e:
                        rec["rand2_phi"] = None
                        rec.setdefault("err", {})["rand2"] = f"{type(e).__name__}"
                    try:
                        allow3 = select_win1swap(T, RAND2_K, np.random.default_rng(
                            SEED + 4241 + zlib.crc32(dname.encode()) % 100003))
                        m3 = mask_from_allow(allow3, mdt)
                        H3, _ = hidden_ctl(model, ids, None, m3, dev)
                        rec["win1swap_phi"] = phi_of_hidden(H3[mid])["phi"]
                        rec["win1swap_dist"] = median_dist(allow3)
                        del m3, H3
                    except Exception as e:
                        rec["win1swap_phi"] = None
                        rec.setdefault("err", {})["win1swap"] = f"{type(e).__name__}"
                per_doc[dname] = rec
                # r2c-проход для доков пула (режим "8": все TEXTS; "full": только корпусные доки
                # обрабатываются ниже, отдельно — здесь их нет)
                if dname in r2c_pool and dname in TEXTS:
                    try:
                        rec["r2c"], _ = r2c_doc_pass(model, ids, S_mid, H_win_store.get(dname),
                                                     mid, dev, mdt, dname)
                    except Exception as e:
                        rec["r2c"] = {"err": f"{type(e).__name__}: {e}"}
                        traceback.print_exc()
            except Exception as e:
                rec["err"] = rec.get("err") or {}
                rec["err"]["base"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()          # в лог, не в артефакт (иначе баг теряется)
                per_doc[dname] = rec
                if is_cuda_err(e):
                    poisoned = f"{dname}/base"
                continue
            b = (rec.get("base") or {}).get("phi")
            print(f"    {dname}: T={T} base={_r(b)} "
                  + ("err=" + str(rec["err"]) + " " if rec.get("err") else "")
                  + " ".join(f"{a}k4={_r(rec['arms'].get(a, {}).get('4'))}" for a in ARMS), flush=True)
        if poisoned is not None:
            print(f"  !!! контекст отравлен в {poisoned}: данные после этой ячейки не валидны", flush=True)
            out["context_poisoned_at"] = poisoned
        out["base"]["phi"] = med([d.get("base", {}).get("phi") for d in per_doc.values()])
        for block, agg in (("arms_med", "arms"), ("dist_sel", "dist_sel"), ("n_sel", "n_sel"),
                           ("overlap", "overlap"), ("junk_share", "junk_share"),
                           ("phi_tail", "phi_tail")):
            for arm in ARMS:
                out[block][arm] = {str(k): med([d.get(agg, {}).get(arm, {}).get(str(k))
                                                for d in per_doc.values()]) for k in KS}
        out["rand2_phi"] = med([d.get("rand2_phi") for d in per_doc.values()])
        out["win1swap_phi"] = med([d.get("win1swap_phi") for d in per_doc.values()])
        out["win1swap_dist"] = med([d.get("win1swap_dist") for d in per_doc.values()])
        keys = set()
        for d in per_doc.values():
            keys |= set(d.get("desc") or {})
        for key in sorted(keys):
            out["desc"][key] = med([d["desc"].get(key) for d in per_doc.values()
                                    if isinstance((d.get("desc") or {}).get(key), (int, float))])
        out["docs"] = per_doc
        # ---- r2c: корпусные доки (режим "full") + агрегаты по модели + perm_meta
        if S11_R2C_MODE == "full" and poisoned is None:
            for dname in list(R2C_DOCS)[: R2C_NMODEL.get(name, 8)]:
                text = R2C_DOCS[dname]
                ids = tokens_of(tok, text, MAXLEN_R2C)
                T = len(ids)
                try:
                    H, atts = hidden_attn(model, ids, None, dev)
                    S_mid_c = atts[mid - 1]
                    rec_c, _ = r2c_doc_pass(model, ids, S_mid_c, None, mid, dev, mdt, dname)
                    per_doc[dname] = {"n_tokens": int(T), "r2c_only": True, "r2c": rec_c}
                    print(f"    r2c {dname}: T={T} " +
                          " ".join(f"{a}={_r(rec_c['phi'].get(a))}" for a in R2C_ALL_ARMS), flush=True)
                except Exception as e:
                    per_doc[dname] = {"n_tokens": int(T), "r2c_only": True,
                                      "r2c": {"err": f"{type(e).__name__}: {e}"}}
                    traceback.print_exc()
        out["r2c"] = r2c_aggregate(name, per_doc, poisoned)
        # доза-лестница G7_dose (TZ §6.2): фиксировано — gpt2-124M × DOSE_DOC (T=126);
        # самоизолирована (свои форварды), не зависит от r2c-пула доков
        if name == FP32_MODEL and DOSE_DOC in per_doc and poisoned is None:
            try:
                ladder = _dose_ladder(model, tok, dev, mid, DOSE_DOC)
                out["r2c"]["perm_meta"]["live_ladder"] = ladder
                print(f"    dose_ladder: {ladder}", flush=True)
            except Exception as e:
                out["r2c"]["perm_meta"]["live_ladder"] = {"error": f"{type(e).__name__}: {e}"}
                traceback.print_exc()
        # ---- контроль bf16 vs fp32: r1 — gpt2; r2c full — все модели (TZ §7, P5 r2)
        if (name == FP32_MODEL or (S11_R2C_MODE == "full")) and poisoned is None:
            try:
                out["fp32"] = fp32_control(tok, path, dev, per_doc, mid)
            except Exception as e:
                out["fp32"] = {"error": f"{type(e).__name__}: {e}"}
                traceback.print_exc()
        return out
    finally:
        free(model)


def r2c_aggregate(name, per_doc, poisoned):
    """Агрегаты r2c по модели (TZ §2.3/§3/§7): ось A (Z, Z_norm, Δ, sd_perm, z_excluded),
    ось B (4 контраста, медиана по-доковых разностей), deg/floor frac, dist_stats, perm_meta
    (8 полей), live_ladder (доза-лестница, gpt2 × DOSE_DOC)."""
    docs = [d for d in per_doc.values() if (d.get("r2c") or {}).get("phi")]
    if not docs:
        return {"error": "нет доков с r2c-данными", "n_docs_r2c": 0}
    names = [dname for dname, rec in per_doc.items() if (rec.get("r2c") or {}).get("phi")]
    agg = {"n_docs_r2c": len(names), "docs": names, "per_doc": {
        d: {k: rec["r2c"][k] for k in ("T", "phi", "perm", "contrast", "w_gap", "t_per_forward")
            if k in rec["r2c"]} for d, rec in per_doc.items() if d in names}}
    # --- ось A (по носителю)
    axis_a = {}
    z_excluded_all = {}
    for arm in PERM_ARMS:
        zs = [per_doc[d]["r2c"]["perm"][arm]["z"] for d in names
              if per_doc[d]["r2c"]["perm"][arm]["z"] is not None]
        dd = [per_doc[d]["r2c"]["perm"][arm]["d"] for d in names
              if per_doc[d]["r2c"]["perm"][arm]["d"] is not None]
        n_def = len(zs)
        Z = float(np.mean(zs)) * np.sqrt(n_def) if n_def else None
        P = PERM_ARMS[arm][2]
        Z_norm = Z / np.sqrt(1 + 1 / P) if Z is not None else None
        allp = [v for d in names for v in per_doc[d]["r2c"]["perm"][arm]["perms"]]
        axis_a[arm] = {
            "Z": Z, "Z_norm": Z_norm,
            "d_med": float(np.median(dd)) if dd else None,   # Δ = median_d(φ_факт − mean_perm)
            "sd_perm": float(np.std(np.asarray(allp, dtype=float), ddof=1)) if len(allp) > 1 else None,
            "sign_pos": f"{sum(1 for z in zs if z > 0)}/{n_def}",
            "n_defined": n_def,
            "z_excluded": [d for d in names if per_doc[d]["r2c"]["perm"][arm]["z"] is None],
            "p_doc_min": min(per_doc[d]["r2c"]["perm"][arm]["p"] for d in names),
        }
        z_excluded_all[arm] = axis_a[arm]["z_excluded"]
    agg["axis_a"] = axis_a
    # --- ось B (контрасты на общих строках; per-doc разности уже в per_doc)
    axis_b = {}
    for cname, (a, b) in CONTRASTS_R2C.items():
        vals = [per_doc[d]["r2c"]["contrast"][cname] for d in names
                if per_doc[d]["r2c"]["contrast"][cname] is not None]
        n = len(vals)
        dsd = float(np.std(vals, ddof=1)) if n > 1 else None
        t = float(np.mean(vals)) / (dsd / np.sqrt(n)) if (dsd is not None and dsd > 0) else None
        # p-значение одностороннего парного t (гипотеза: факт > нуль): p = 1 − CDF(t);
        # при n≥8 нормальная аппроксимация достаточна (решение — порог 0.10, ревью §3.1)
        p_t = None
        if t is not None and n > 1:
            from math import erf, sqrt as _sqrt
            p_t = float(0.5 * (1.0 - erf(t / _sqrt(2.0))))
        axis_b[cname] = {
            "d_med": float(np.median(vals)) if vals else None,   # Δ_shape
            "sd": dsd, "t": t, "p_t": p_t,
            "sign_pos": f"{sum(1 for v in vals if v > 0)}/{n}",
            "n": n, "rows": max(ARMS_R2C[a][1], ARMS_R2C[b][1]),
            "per_doc": {d: per_doc[d]["r2c"]["contrast"][cname] for d in names},
        }
    agg["axis_b"] = axis_b
    # --- deg_frac: доля строк i < ROWMIN_arm, где маска == окно win@k=4 (TZ §3.3; дескриптор;
    #     win/perm_w4k = 1.0 по построению — строки i<4 по определению равны окну win@k=4)
    Tref = MAXLEN_R2C
    win4 = carrier_allow(Tref, (0, 1, 2, 3))
    deg_frac = {}
    dist_stats = {}
    for arm, (offs, rows0, *_) in {"win": ((0, 1, 2, 3), 4), **ARMS_R2C,
                                   **{a: (v[0], v[1], v[2]) for a, v in PERM_ARMS.items()}}.items():
        allow = carrier_allow(Tref, offs)
        eq = sum(1 for i in range(rows0) if bool((allow[i] == win4[i]).all()))
        deg_frac[arm] = eq / rows0
        # dist_stats по строкам i >= rows0 (те, что входят в φ)
        dists = [i - j for i in range(rows0, Tref) for j in np.flatnonzero(allow[i])]
        if dists:
            df = np.asarray(dists, dtype=float)
            dist_stats[arm] = {"mean": float(df.mean()), "med": float(np.median(df)),
                               "p90": float(np.percentile(df, 90)), "p99": float(np.percentile(df, 99)),
                               "max": float(df.max()), "far_frac": float((df >= 4).mean()),
                               "n_pairs": int(df.size)}
    agg["deg_frac"] = deg_frac
    agg["dist_stats"] = dist_stats
    # --- floor_frac: доля доков с φ == 0.005 (нижняя граница сетки fit_phi; U10)
    floor_frac = {}
    for arm in list(ARMS_R2C) + ["win"] + list(PERM_ARMS):
        vals = [per_doc[d]["r2c"]["phi"][arm] for d in names
                if per_doc[d]["r2c"]["phi"].get(arm) is not None]
        floor_frac[arm] = (sum(1 for v in vals if v == 0.005) / len(vals)) if vals else None
    agg["floor_frac"] = floor_frac
    # --- w_gap (медиана и p10 по докум)
    gaps = [per_doc[d]["r2c"]["w_gap"] for d in names if per_doc[d]["r2c"].get("w_gap") is not None]
    agg["w_gap_med"] = float(np.median(gaps)) if gaps else None
    agg["w_gap_p10"] = float(np.percentile(gaps, 10)) if gaps else None
    # --- live: максимумы по докум
    agg["live"] = {
        "identity_max_dev": max(per_doc[d]["r2c"].get("live_id_eager", 0.0) for d in names),
        "identity_max_dev_rel": max(per_doc[d]["r2c"].get("live_id_eager_rel", 0.0)
                                    for d in names),
        # multiset_dev — по ВСЕМ 3 perm-носителям (live_multiset — список по PERM_ARMS;
        # ревью r2c.3 MINOR-1: [0] покрывал только perm_w4)
        "multiset_dev": max(max(per_doc[d]["r2c"]["live_multiset"])
                           if per_doc[d]["r2c"].get("live_multiset") else 0.0 for d in names),
        "perm_changes_H": [max(rec["r2c"]["live_dH_rel"]) for d, rec in per_doc.items()
                           if d in names and rec["r2c"].get("live_dH_rel")],
    }
    tf = [per_doc[d]["r2c"]["t_per_forward"] for d in names
          if per_doc[d]["r2c"].get("t_per_forward") is not None]
    agg["t_per_forward_med"] = float(np.median(tf)) if tf else None
    # --- perm_meta: 8 полей (TZ §7, ревью A N6)
    plans_sha = _plans_sha256(names, per_doc)
    agg["perm_meta"] = {
        "mechanism": "ALL_ATTENTION_FUNCTIONS:prism_perm",
        "P": P_PERM,
        "identity_max_dev": agg["live"]["identity_max_dev"],
        "multiset_dev": agg["live"]["multiset_dev"],
        "live_ladder": agg.get("live_ladder", {}),
        "plans_sha256": plans_sha,
        "synth_recovery": _synth_recovery(),
        "z_excluded": z_excluded_all,
    }
    return agg


def _plans_sha256(names, per_doc):
    """sha256 конкатенации СТАТИСТИЧЕСКИХ планов перестановок (P на (док, носитель)): те же
    сиды (crc32(док) % 2^31 + SEED_R2C, новый rng на (док, носитель)) и тот же perm_plan, что в
    r2c_doc_pass. live-план (seed 0, контроль dH_rel) не входит — он не часть нулевого
    распределения; статистические планы — побайтово те же, что в хуке (U5)."""
    import hashlib
    h = hashlib.sha256()
    for d in names:
        t = ((per_doc.get(d) or {}).get("r2c") or {}).get("T")
        if not isinstance(t, int):
            continue
        for arm in PERM_ARMS:
            allow = carrier_allow(t, PERM_ARMS[arm][0])
            rng = np.random.default_rng(_zlib_r2c.crc32(d.encode()) % (2 ** 31) + SEED_R2C)
            for _ in range(PERM_ARMS[arm][2]):
                h.update(perm_plan(allow, rng).tobytes())
    return h.hexdigest()[:32]


def _synth_recovery():
    """Гейт (c): восстановление известного Δ_true (TZ §6.2). Дословная конструкция
    phi_synth_power.py: AR(1)(p) D=64, единичные состояния, Δ_true=p ∈ {0, 0.10, 0.30},
    tol 0.05. Вычисляется на месте (дёшево: 150 траекторий × 320×64), не глазами."""
    T, D, N = 320, 64, 50
    d_true, d_hat, worst = [], [], 0.0
    for p in (0.00, 0.10, 0.30):
        phis = []
        for seed in range(N):
            rng = np.random.default_rng(seed)
            x = rng.normal(size=D)
            U = np.zeros((T, D))
            U[0] = x / np.linalg.norm(x)
            for t in range(1, T):
                x = p * x + rng.normal(size=D)
                U[t] = x / np.linalg.norm(x)
            phis.append(fit_phi(unit_delta_acf(U, kmax=10)))
        phis = np.asarray(phis)
        d_true.append(p)
        d_hat.append(float(np.median(phis)))
        worst = max(worst, float(np.abs(phis - p).max()))
    return {"delta_true": d_true, "delta_hat": d_hat, "max_abs_err": worst, "tol": 0.05}


def _dose_ladder(model, tok, dev, mid, dname):
    """Доза-лестница G7_dose (TZ §6.2 d): Δφ(f), f ∈ {0.25, 0.5, 1.0} — перестановка на
    доле f строк носителя perm_w4. Фиксировано: gpt2-124M × DOSE_DOC (TZ §6.2). P=8 повторов
    на дозе; сид 1700+int(f*100) (детерминированный, не статистический сид perm_w4).
    act = фактическое спаривание носителя (identity); Δφ(f) = act − mean_perm(f)."""
    ids = tokens_of(tok, TEXTS[dname], MAXLEN_R2C)
    T = int(len(ids))
    allow = carrier_allow(T, (1, 2, 3, 4))
    H_act = fwd_r2c(model, ids, allow, mid, "identity", None, dev)
    act = phi_of_hidden(H_act[4:])["phi"]
    out = {}
    for f in (0.25, 0.5, 1.0):
        rng = np.random.default_rng(1700 + int(f * 100))
        phis = []
        for _ in range(P_PERM):
            Hp = fwd_r2c(model, ids, allow, mid, "perm", perm_plan_dose(allow, rng, f), dev)
            phis.append(phi_of_hidden(Hp[4:])["phi"])
        phis = [x for x in phis if x is not None]
        out[f"{f:.2f}"] = act - float(np.mean(phis))
    return out


def fp32_control(tok, path, dev, per_doc, mid):
    """4 дока × k=4 × 3 плеча в fp32: сдвигает ли точность сам контраст (|Δ32-Δ16|)."""
    model32, _ = load_model(path, dtype=torch.float32)
    try:
        force_eager(model32)
        res = {"docs": {}, "dtype": "float32", "k": K_MAIN, "arms": FP32_ARMS}
        for dname in list(per_doc)[:4]:
            text = TEXTS[dname]
            ids = tokens_of(tok, text, MAXLEN)
            T = len(ids)
            H, atts = hidden_attn(model32, ids, None, dev)
            _got = [li for li, a in enumerate(atts) if a is not None]
            S_all, _ = mean_maps(atts)
            cand = np.ones(T, dtype=bool)
            cand[0] = False
            plans = {"win": select_window(T, K_MAIN),
                     "topk_nosink": select_topk(S_all, K_MAIN, cand),
                     "topk_all": select_topk(S_all, K_MAIN)}
            rec = {}
            for arm in FP32_ARMS:
                m = mask_from_allow(plans[arm], torch.float32)
                Hm, _ = hidden_ctl(model32, ids, None, m, dev)
                rec[arm] = phi_of_hidden(Hm[mid])["phi"]
            res["docs"][dname] = rec
            print(f"    fp32 {dname}: " + " ".join(f"{a}={_r(rec[a])}" for a in FP32_ARMS), flush=True)
        for k in ("topk_nosink", "topk_all"):
            d16 = [(((per_doc[d].get("arms") or {}).get(k) or {}).get("4"),
                    ((per_doc[d].get("arms") or {}).get("win") or {}).get("4"))
                   for d in res["docs"] if d in per_doc]
            d16 = [(a, b) for a, b in d16 if a is not None and b is not None]
            d32 = [(res["docs"][d][k], res["docs"][d]["win"]) for d in res["docs"]
                   if res["docs"][d][k] is not None and res["docs"][d]["win"] is not None]
            if d16 and d32:
                m16 = float(np.median([a - b for a, b in d16]))
                m32 = float(np.median([a - b for a, b in d32]))
                res[f"delta16_{k}"] = m16
                res[f"delta32_{k}"] = m32
                res[f"shift_{k}"] = m32 - m16
        return res
    finally:
        free(model32)


def _r(v):
    return "--" if v is None else f"{v:.3f}"


def stage_has_data(out):
    """Успех S11: хотя бы одна ячейка плечо×k содержит число (сетка null = баг, не результат);
    для r2c — дополнительно: хотя бы один док с r2c-данными у хотя бы одной модели."""
    for m in (out.get("models") or {}).values():
        for k, v in ((m.get("arms_med") or {}).get("topk_all") or {}).items():
            if isinstance(v, (int, float)) and v == v:
                return True
    for m in (out.get("models") or {}).values():
        if (m.get("r2c") or {}).get("n_docs_r2c", 0) > 0:
            return True
    return False


def main(stage):
    stage.out["ks"] = KS
    stage.out["arms"] = ARMS
    stage.out["seed"] = SEED
    stage.out["maxlen"] = MAXLEN
    stage.out["ndoc"] = len(TEXTS)
    stage.out["rows0"] = ROWS0
    stage.out["k_main"] = K_MAIN
    # r2c-провенанс (TZ §7): версия, плечи, строки φ, n_model, пилот-референс, MDE-входы
    stage.out["s11_version"] = "r2c"
    stage.out["r2c_mode"] = S11_R2C_MODE
    stage.out["arms_r2c"] = R2C_ALL_ARMS
    stage.out["rows_phi_from"] = {"win": 4, **{a: v[1] for a, v in ARMS_R2C.items()},
                                  **{a: v[1] for a, v in PERM_ARMS.items()}}
    stage.out["n_model"] = dict(R2C_NMODEL)
    stage.out["pilot_ref"] = {"path": PILOT_REF["path"], "sha256": PILOT_REF["sha256"]}
    stage.out["mde_inputs"] = {"sd_perm": dict(PILOT_REF["sd_perm"]),
                               "sd_shape": dict(PILOT_REF["sd_shape"]),
                               "P": P_PERM, "n": dict(PILOT_REF["n_model"])}
    stage.out["seed_r2c"] = SEED_R2C
    for name, path in apply_model_override(MODELS):
        # модель берётся ЦЕЛИКОМ или не берётся: частичная модель ломает парность доков
        done = [v.get("duration_s") for v in stage.out["models"].values() if v.get("duration_s")]
        est = max(done) if done else 0
        if stage.left() < max(240, est * 1.15):
            stage.skip(f"перед {name} (оценка модели {est:.0f} с)")
            return
        try:
            print(f"\n### {name} осталось {stage.left()/60:.0f} мин", flush=True)
            t0 = time.time()
            r = measure(name, path, stage.dev)
            r["duration_s"] = round(time.time() - t0, 1)
            r["elapsed_s"] = r["duration_s"]
            stage.out["models"][name] = r
            print(f"  {name} за {r['duration_s']:.0f} с, base={_r(r['base']['phi'])}", flush=True)
            for arm in ARMS:
                print(f"   {arm:12s} " + " ".join(f"k{k}:{_r(r['arms_med'][arm][str(k)])}" for k in KS)
                      + f"   dist4={_r(r['dist_sel'][arm]['4'])} ovl4={_r(r['overlap'][arm]['4'])}"
                        f" junk4={_r(r['junk_share'][arm]['4'])}", flush=True)
        except Exception as e:
            stage.err(name, e)


stage = Stage(STAGE, MARKER, "PHI_BUDGET_S11", default_budget=3600)
run_stage(stage, main)
