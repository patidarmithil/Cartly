# 11 — Query Cases by Category

People ask for a saree, a laptop, a bag of rice and a book in four different ways. This doc lists the kinds of query each group gets, what is hard about each, and what the system does. It exists for three reasons:

1. To decide, before building, what each group needs: which attributes, which rule slots, which search lists.
2. To seed the hand-written test set (G1 in [09](09-evaluation-and-phases.md)). Every case below should appear there at least twice in different words.
3. To find the cases the first plan did not cover. Those are collected at the end as changes to the design.

Nothing here is measured. The example queries are written by hand, not taken from real users.

## Category profiles

A **category profile** is one block of configuration per group. The code is the same for every group; the profile is what changes. It is chosen as soon as the category is known, which is usually in the rule parser, a few milliseconds into the request.

| Profile field | What it controls |
|---------------|------------------|
| `image_role` | `visual`, `supporting` or `minimal` (see [02](02-dataset.md)). Decides whether the image search list runs |
| `weights` | Default fusion weights for image, text and keyword lists |
| `attrs` | The 4–8 category attributes that exist as filters |
| `slots` | Extra things the rule parser looks for: size, pack weight, author, exam name |
| `hard_by_default` | Which stated constraints may never be relaxed silently |
| `rank` | Small changes to the ranking weights and the variety rule |
| `chips` | Clarifying chips shown for a vague query |
| `note_style` | One line telling Qwen what a useful note is for this group, and what it must not say |

### Profiles at a glance

Weights are image / text / keyword. They are starting values, tuned in Phase 8.

| Group | Role | Weights | Key attributes | Clarifying chips |
|-------|------|---------|----------------|------------------|
| Women's clothing | visual | .50 / .30 / .20 | type, fabric, fit, sleeve, length, occasion, pattern | occasion, budget, fabric |
| Men's clothing | visual | .50 / .30 / .20 | type, fabric, fit, sleeve, occasion, pattern | fit, budget, occasion |
| Footwear | visual | .40 / .40 / .20 | type, use, closure, sole, size range | use, gender, size |
| Bags, watches, accessories | visual | .45 / .35 / .20 | type, material, capacity or dial, strap | type, gender, budget |
| Jewellery | visual | .55 / .25 / .20 | type, base metal, plating, stone, style | type, style, occasion |
| Mobiles and accessories | supporting | .10 / .40 / .50 | RAM, storage, battery, camera, 5G, `fits_model` | budget, brand, main use |
| Laptops and computers | supporting | .10 / .40 / .50 | processor, RAM, storage, screen, GPU, weight | use, budget, screen size |
| Audio | supporting | .15 / .45 / .40 | form, wireless, noise cancelling, battery hours | form, budget, use |
| TVs, cameras, wearables | supporting | .10 / .40 / .50 | screen size, resolution, panel, smart OS | size, budget, room |
| Home and kitchen | supporting | .25 / .45 / .30 | type, capacity, wattage, material, size | room, type, budget |
| Beauty and personal care | supporting | .15 / .55 / .30 | type, skin or hair type, concern, key ingredient, volume | concern, skin type, budget |
| Sports and fitness | supporting | .25 / .45 / .30 | sport, level, size, material | sport, level, budget |
| Toys and baby | supporting | .25 / .50 / .25 | age range, type, skill, battery needed | age, type, budget |
| Car and bike accessories | supporting | .15 / .40 / .45 | type, `fits_vehicle`, material, certification | vehicle, type |
| Stationery and office | supporting | .20 / .40 / .40 | type, pack count, size, color | type, pack size |
| Books | minimal | 0 / .60 / .40 | author, genre, topics, audience, language, format, pages, year | topic, level, language |
| Grocery and gourmet | minimal | 0 / .50 / .50 | type, pack weight, unit price, diet, veg mark, flavour | diet, pack size, brand |
| Digital goods | minimal | 0 / .40 / .60 | type, platform, licence length, devices, value | platform, length, value |

For `minimal` groups the image weight is zero, so the SigLIP2 text encoder is not run for the query at all. That saves one encoder pass on the path to the cards.

## Cases every group shares

| Case | Example | What the system does |
|------|---------|----------------------|
| Plain search | "black running shoes" | Rules find category and color. Default weights. Twelve cards |
| Budget | "under 3000", "3000 ke andar", "between 500 and 1000" | Rule parser sets `price.max_inr` and `min_inr`. Hard filter. Never relaxed silently |
| Brand as maker | "boAt earbuds" | Brand dictionary hit, Laya `brand_role = made_by_brand`. Hard filter |
| Brand as comparison | "like Nike but cheaper" | `compared_against`. Style hint in the search text, price below that brand's median in the group |
| Negation | "not polyester", "without sugar", "no Chinese brands" | A negation cue word in front of a known value puts it in `exclude`. See the design changes at the end |
| Best or top | "best earbuds under 2000" | Budget hard. Sort stays relevance, quality weight raised. Qwen explains the trade-offs |
| Cheapest | "cheapest 1TB SSD" | Sort by price ascending, after a minimum-quality floor so junk does not win |
| Vague | "something nice for my mom" | `specificity = 0`. A broad result is shown at once, with chips beside it: category, budget, occasion |
| Gift | "gift for a 10 year old boy" | Rules find age and gender. No category, so Laya's `category_l1` is asked. Top two groups are searched and shown as two rows |
| Known item | "Atomic Habits", "Redmi Note 13 Pro" | Looks like a title or model name: few words, high keyword score for one product. Keyword weight raised. That product first, close variants after |
| Similar to a named item | "books like Atomic Habits", "phones like OnePlus Nord" | The anchor is named, not shown on screen. Find it by keyword first, then use its stored vectors. See the design changes |
| Follow-ups | "only cotton", "cheaper", "sort by rating", "more like the 2nd" | As in [04](04-retrieval-ranking.md). Mostly no new encoding and no Qwen |
| Question about a product | "is it good for daily use?" | Load that product's facts and review summary. Qwen answers from them only |
| Compare | "compare the first two" | Facts of both to Qwen, with a longer output cap |
| Two things at once | "shirt and matching trousers" | Split on "and" between two category words. Two searches at most, two rows of six |
| Not in the catalog | "iPhone 17", "PS6" | The catalog is from 2023. Keyword list returns nothing close, so say so plainly and show the nearest (same brand, newest model present) |
| Out of scope | "write my essay", "track my order" | Fixed polite reply. No models beyond Laya |
| Mixed language | "sasta wala dikhao", "neela kurta 500 tak" | Rule lexicons cover common Hinglish words. Beyond that, the multilingual Laya checkpoint if it passes its gate |

## Cases by group

### Women's clothing

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "red saree for wedding" | "Wedding" is an occasion, not a word in most titles | `occasion = wedding` as a soft filter from vision tags. Image weight high |
| "floral kurti cotton under 800" | Three constraints of different strength | Budget hard, category hard, fabric soft, pattern soft |
| "oversized white shirt" | "Oversized" is a fit, seen in the picture | `fit` from vision tagging. Visual preset |
| "dress like the one Alia wore" | A celebrity reference the catalog cannot resolve | No such field. Treat as vague: show dresses, offer chips. Do not pretend to know |
| "kurta set with dupatta" | "With" means a set, not a print | Laya `brand_role` is not involved. "Set" and "dupatta" are keywords and an `attrs.set` flag |
| "size XL anarkali" | Sizes are per variant, often missing | Size is a soft filter. Card says "check sizes on Amazon" when unknown |
| "something to wear to office" | No category at all | Laya picks the group. Chips: kurta, shirt, trousers, dress |
| Photo of a dress | No text | Image search. Category guessed from top results, shown as a removable chip |

### Men's clothing

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "blue jeans having nike design" | Brand word that is a print, not a maker | The worked example in [01](01-architecture.md). `logo_or_print_on_item`, boost on `logo_brands` |
| "plain black t-shirt pack of 3" | Pack count | Rule slot `pack_count`. Soft filter |
| "formal shirt for interview" | Use, not a spec | `occasion = formal`. Text weight raised |
| "slim fit chinos 32 waist" | Numeric size mixed into the text | Size slot. Soft filter |
| "kurta pajama for Diwali" | Festival as occasion | Mapped to `occasion = festive` by the synonym table |
| "t-shirt with anime print" | The print's subject | `graphic` and `image_text` from vision tagging. Image and text lists both matter |
| "winter jacket not leather" | Negation | `exclude: material = leather` |

### Footwear

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "running shoes size 9 under 3000" | Size availability is not in the data | Budget hard, use hard, size shown as a chip with a note that sizes are checked on Amazon |
| "shoes for flat feet" | A need, answered by reviews and descriptions | Text search over description and review summary. Qwen may quote the review summary. It gives no medical advice |
| "white sneakers" | Purely visual | Visual preset |
| "formal shoes brown leather lace-up" | Four attributes | Category hard, the rest soft |
| "chappal for daily use" | Hindi word for a type | Synonym table: chappal → slippers |
| "shoes like the first one but black" | Similar with a change | Blend the anchor's image vector with the text, color as a soft filter |

### Bags, watches, accessories

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "laptop backpack 15.6 inch waterproof" | A bag query that contains "laptop" | Head-noun rule: the last category word wins, so this is a bag. See "accessory or device" below |
| "analog watch for men black dial" | Dial color, not strap color | `attrs.dial_color` from vision tagging. Soft |
| "wallet for dad" | Gift wording | Gender from "dad". Category clear. Normal search |
| "sunglasses for round face" | Advice the catalog cannot ground | Shape attribute if tagged. Qwen may not invent face-shape advice; it describes the frames |
| "smartwatch" typed here | Belongs to another group | Category synonym table sends it to wearables |

### Jewellery

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "gold earrings under 500" | "Gold" as a color or plating, not solid gold | `plating = gold` and `color_family = gold`. The card states "gold-plated" from the title. Never implies solid gold |
| "oxidised jhumka" | Style words specific to India | Synonym table and vision tags. Visual preset |
| "necklace set for bride" | Occasion | `occasion = bridal`. Soft |
| "minimal chain for daily wear" | "Minimal" is a look | Image list carries it |

### Mobiles and accessories

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "phone under 15000 with best camera" | "Best camera" is a ranking wish, not a filter | Budget hard. Rank by the `camera` aspect score from review summaries where present, else main camera megapixels. Qwen says which signal was used |
| "8GB RAM 128GB 5G phone" | Pure specs | Spec preset. Numeric attributes as hard filters, because the user stated them exactly |
| "iPhone 15 cover" | A phone name in an accessory query | Head-noun rule: "cover" wins. `fits_model = iphone 15` as a hard filter |
| "charger for Samsung S23" | Compatibility | `fits_model` where parsed from the title, else keyword match. Card says "check compatibility on Amazon" when unsure |
| "phone for my parents" | A use the specs do not name | Teacher-written `best_for` tags (large screen, simple, long battery). Text weight raised |
| "which of these has the best battery?" | A question over shown items | Reads `battery_mah` of the shown cards. Code can answer it; Qwen writes one line |

### Laptops and computers

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "laptop for coding under 60000" | Use mapped to specs | `best_for = programming` tag, and a rule that raises 16 GB RAM and SSD in ranking |
| "i5 12th gen 16GB 512 SSD" | Model tokens | Keyword list dominates. Exact attribute filters |
| "gaming laptop RTX 4060" | The GPU must match exactly | `gpu` hard, since it was stated |
| "lightweight laptop for travel" | "Lightweight" is relative | `weight_class` attribute. Soft |
| "mechanical keyboard blue switches" | A sub-attribute few listings structure | Keyword and text lists. No filter |
| "is 8GB enough for coding?" | A general question, not about a product | Out of the note's scope. A short fixed reply, then offer laptops with 16 GB |

### Audio

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "earbuds with ANC under 2000" | An acronym | Synonym: ANC → noise cancelling. Attribute hard, budget hard |
| "headphones with good bass" | A quality judged in reviews | `bass` aspect score from review summaries, where they exist |
| "bluetooth speaker for party" | Use | `best_for`. Text weight raised |
| "neckband 40 hour battery" | A number with a unit | Rule slot `battery_hours >= 40`. Soft, because listings exaggerate |

### TVs, cameras, wearables

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "55 inch 4K TV under 40000" | Three exact constraints | All hard |
| "TV for a small bedroom" | A room, not a size | Mapped to 32–43 inch by a small lookup. Shown as an editable chip so the guess is visible |
| "camera for vlogging" | Use | `best_for`. Text list |
| "smartwatch with calling under 3000" | Feature flag | `attrs.bt_calling`. Hard if tagged, else keyword |

### Home and kitchen

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "mixer grinder 750 watt 3 jar" | Specs | Spec preset for this query, set by the presence of numbers with units |
| "king size cotton bedsheet" | Size as a word | `size = king`. Hard |
| "boho wall hanging" | Purely visual, inside a `supporting` group | Sub-category `decor` has role `visual`, so the visual preset applies |
| "non-stick pan induction compatible" | A compatibility flag | `attrs.induction`. Soft, keyword backup |
| "storage boxes for kitchen" | Broad | Chips: material, set size |
| "pressure cooker 5 litre" | Capacity with a unit | Rule slot. Hard |

### Beauty and personal care

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "sunscreen for oily skin SPF 50" | Skin type and a number | `skin_type` soft, `spf >= 50` hard |
| "shampoo for hair fall" | A concern. Sits close to a medical claim | `concern = hair fall` from the label text. Qwen repeats what the product says it is for and never says it will work |
| "paraben free face wash" | A "free from" claim | `free_from` list, taken from the listing. Hard |
| "lipstick nude shade matte" | Shade is visual | Image weight raised for makeup sub-categories |
| "is this safe in pregnancy?" | A medical question | Fixed reply: Cartly cannot advise on that, check with a doctor. No Qwen |

### Sports and fitness

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "yoga mat 6mm" | Thickness | Rule slot. Hard |
| "cricket bat for leather ball" | Use that implies a type | Keyword and text lists |
| "dumbbells 5kg pair" | Weight and count. The same "kg" slot means pack weight in grocery | Slots are read through the profile, so "kg" here fills `weight_kg` |
| "badminton racket for beginners" | Level | `level = beginner` from the teacher tags |

### Toys and baby

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "toys for 3 year old" | Age must fall inside a range | `age_min <= 3 <= age_max`. Hard, because it is a safety matter |
| "educational toys for toddlers" | "Toddler" is an age band | Lookup: toddler → 1–3 years |
| "lego type building blocks" | A brand used as a type | `compared_against`. Not a brand filter |
| "diapers size M pack of 50" | Size and count | Rule slots. Unit price shown |

### Car and bike accessories

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "seat cover for Swift" | Vehicle compatibility | `fits_vehicle = swift`, parsed from titles. Hard when present, keyword otherwise |
| "ISI helmet full face" | Certification | `attrs.certification`. Hard |
| "bike cover for Royal Enfield" | A brand that is a vehicle, not the maker | Vehicle dictionary is checked before the brand dictionary in this profile |
| "car phone holder" | Two category words | Head-noun rule: "holder" |

### Stationery and office

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "blue gel pens pack of 10" | Pack count | Rule slot. Unit price shown |
| "A4 notebook 200 pages ruled" | Three small specs | Soft filters, keyword backup |
| "gift for a teacher" | Gift | Two groups searched, two rows |

### Books

Image role is `minimal`. There is no image search. Understanding leans on the text vector and on tags the teacher model writes offline: `topics`, `audience`, `genre`.

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "money education books" | The words differ from how books are described: "personal finance", "investing", "financial literacy" | Rule finds `books`. Text vector closes the gap, helped by the offline `topics = [personal finance]` tag. Chips: beginner or advanced, India-specific |
| "Atomic Habits" | A known item | Short query, one strong keyword hit. Keyword weight raised. Other formats of the same book collapse into one card |
| "books by Morgan Housel" | Author, not publisher | Author dictionary built from the catalog. `attrs.author` hard |
| "books like Rich Dad Poor Dad" | The anchor is named, not on screen | Find the title by keyword, then search by its stored text vector, excluding itself |
| "UPSC polity book latest edition" | Exam name, and "latest" | Exam dictionary (UPSC, JEE, NEET, CAT, SSC). Sort by `year` descending within matches. The catalog stops at 2023 and the note says so |
| "Hindi novels" | Language of the book, not of the query | `language = hindi`. Hard |
| "story books for 5 year old" | Age | `audience = age 4–6`. Hard |
| "class 10 maths NCERT" | Class and board | Rule slots `class`, `board`. Keyword list |
| "short books under 200 pages" | A number that is not a price | "Pages" after the number routes it to `attrs.pages`, not to budget |
| "paperback only" | Format | `format`. Hard |
| "self help books under 300" | Budget on a group that may lack ₹ prices | Budget hard. Books with no ₹ price are hidden, and the result says how many. For now (2026-10-18) the budget is ignored for books instead, since only one book has a ₹ price; switch back if book prices are filled |
| "is this book good for beginners?" | A question | Review summary and `audience` to Qwen |

The ranker changes a little for books: popularity counts more (a much-read book is usually the wanted one), and the variety rule becomes "at most two per author".

### Grocery and gourmet

Image role is `minimal`. The pack photo is shown on the card. Offline, a short read of the pack text can confirm facts such as the veg mark or net weight, but only where the title and listing lack them.

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "basmati rice 5kg" | Pack weight is the main constraint | Rule slot `pack_weight`. Hard. Unit price (₹ per kg) on every card |
| "cheapest toor dal per kg" | Compare across pack sizes | Sort by `unit_price`, computed offline from price and pack weight |
| "sugar free biscuits" | A diet claim | `diet` includes `sugar_free`, taken from the listing. Hard |
| "snacks for diabetics" | A health need | Mapped to `sugar_free` and shown as an editable chip. The note states what the pack claims and gives no health advice |
| "vegan protein powder" | Diet and type | Both hard |
| "jain namkeen", "no onion no garlic" | India-specific diet | `diet` includes `jain`. Hard if tagged, keyword otherwise |
| "green tea without sugar" | Negation | `exclude` on an ingredient flag |
| "Tata salt" | A known item bought again and again | Known-item path. Pack sizes collapse into one card with variants listed |
| "healthy breakfast" | Vague and judgemental | Chips: oats, muesli, millets. Cartly does not rank foods by healthiness |
| "organic honey 500g under 400" | Three constraints | All hard |

The ranker changes: unit-price fit replaces plain price fit, and the variety rule is "at most two per brand". Listings from 2023 may be gone, so the note never promises availability.

### Digital goods

Image role is `minimal`. Exact tokens matter most, so the keyword list gets the largest weight.

| Query | What is hard | What the system does |
|-------|--------------|----------------------|
| "Amazon gift card 500" | The number is a face value, not a budget | In this profile a bare number fills `value_inr`. "Under 500" would still be a budget |
| "antivirus 1 year 3 devices" | Licence length and device count | Rule slots. Hard |
| "MS Office for Mac" | Platform | `platform = mac`. Hard |
| "Kindle book on investing" | A format that overlaps with books | Category is books, with `format = kindle`. Digital goods and books share the book attributes |
| "PS5 game codes" | Platform, and delivery type | `platform = ps5`, `delivery = code` |
| "free software" | Nothing in a shopping catalog is free | Sort by price ascending. Say plainly that Cartly lists paid products |

## Cross-category cases

| Case | Example | What the system does |
|------|---------|----------------------|
| Accessory or device | "iPhone 15 cover", "laptop bag", "TV wall mount" | Head-noun rule: when two category words appear, the later one is the product and the earlier one becomes `fits_model` or a keyword. If Laya's `category_l1` disagrees with confidence above the cut-off, Laya wins |
| A word that means different things | "apple" (brand or fruit), "kg" (pack or equipment weight), "500" (price, face value or pages) | The category is resolved first, then the profile decides what the slot means. If no category was found, the brand reading is the default and a chip offers the other |
| Number without a unit | "shoes 2000" | Treated as a budget when it is plausible for the group's price range, and shown as a chip that can be removed |
| Occasion shopping | "Diwali gifts under 1000" | No category. Budget hard. Three groups chosen by Laya, one row each |
| Comparison across groups | "tablet or laptop for a student?" | Out of the retrieval design. Fixed reply offering to show each. A candidate for later work |
| Image upload on a `minimal` group | Photo of a book cover | The image list has no vectors for books, so nothing matches. The reply says photos work for things you pick by look, and offers a text box for the title |
| Budget with products that have no ₹ price | "novels under 300" | Those products are hidden. The result line says "N more have no listed price" |
| Health, safety or legal advice | "is this safe for a baby?" | Fixed reply. Facts from the listing may be shown; no judgement is given |

## What these cases change in the design

Each item below was not in the first plan. All are small, and each is reflected in the doc named.

| Change | Why | Where |
|--------|-----|-------|
| Category profiles as one config file | 18 groups behave differently; code should not branch per group | [04](04-retrieval-ranking.md), [03](03-offline-feature-pipeline.md) |
| A fifth weight preset, text-only (`0 / .6 / .4`) | `minimal` groups have no image vectors | [04](04-retrieval-ranking.md) |
| `exclude` in the query plan | Negation: "not leather", "without sugar" | [04](04-retrieval-ranking.md) |
| `named_product` as a `reference` answer | "Books like Atomic Habits": the anchor is named, not shown | [05](05-laya-decision-layer.md) |
| A known-item path | Titles and model names should return that item first | [04](04-retrieval-ranking.md) |
| New rule slots: pack weight and count, pages, age, class and exam, language, format, platform, licence length, face value, `fits_model`, `fits_vehicle` | Constraints that are not price, color or brand | [05](05-laya-decision-layer.md) |
| Head-noun rule for two category words | "iPhone 15 cover" is a cover | [05](05-laya-decision-layer.md) |
| `topics`, `audience`, `best_for` tags written offline | Needs and subjects that titles do not state | [03](03-offline-feature-pipeline.md) |
| `unit_price` computed offline | "Cheapest per kg" | [03](03-offline-feature-pipeline.md) |
| Fixed replies for health, safety and medical questions | A small model must not give that advice | [06](06-qwen-language-layer.md) |
| Per-group results in the evaluation | A good average can hide a broken group | [09](09-evaluation-and-phases.md) |

## Still open

- How many of these cases need Laya, and how many the rules already settle. Phase 5 counts it on the test set.
- Whether the head-noun rule is right often enough, or whether Laya should always decide the category when two category words appear.
- Whether books and digital goods can be sourced with ₹ prices at all (see [02](02-dataset.md)).
- Whether a short read of grocery pack photos is worth its GPU time. The 500-product pilot should include 50 grocery items to find out.
