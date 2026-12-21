# 10 — Frontend Experience Ideas

Ideas only. Design and build come in Phase 10. The backend is the priority until then, but it is being shaped now so these ideas are possible later.

## The principle

**Cartly is a search surface that happens to understand sentences, not a chatbot that happens to show products.** Products are the content. Language is a thin layer of guidance on top. The user should feel they are steering a result set, not waiting for a reply.

What that rules out: a column of alternating speech bubbles, a typing indicator, a paragraph of text before any product appears.

## What the backend already gives the interface

The event stream from [01](01-architecture.md) was designed for this. Each event is a cue for motion.

| Event | What can happen on screen |
|-------|---------------------------|
| `status: understanding` | The search bar's text settles; a thin progress line starts under it |
| `filters` | Chips fly out of the sentence into a filter row: the word "blue" becomes a blue chip |
| `status: searching` | Placeholder cards appear in the grid, shimmering |
| `cards` | Real cards replace placeholders one after another, top-left first |
| `note` | A short line of text writes itself above the grid, word by word |
| `suggestions` | Follow-up chips rise from the bottom |
| `done` | A small timing strip can show "understood 0.3s · searched 0.5s · wrote 2.1s" |

Because the stages are real, the animation is information. Nothing needs a fake spinner.

## Ideas

### 1. The sentence dissolves into filters
The user's sentence stays in the bar for a moment. The words the system understood lift out and become chips: color, category, budget, brand. What remains was not used. The user sees exactly what was understood and can remove any chip to undo it. This is the single most "not a chatbot" move available, and it shows the query-understanding work directly.

### 2. A canvas, not a transcript
One result grid in the centre. A new search does not push the old one up the page. It *transforms* the grid: cards that survive a refinement stay and slide to their new position, new ones fade in, removed ones shrink away. "Only Nike" should look like filtering a set, not like receiving a second message.

### 3. Refinement trail
In place of chat history, a horizontal trail of steps: `running shoes` → `under ₹3,000` → `only Nike` → `sorted by rating`. Clicking a step returns the canvas to that state. This is the conversation, shown as a path.

### 4. The note is a margin annotation
Qwen's text is one or two lines sitting above the grid, like an editor's comment. For comparisons it can attach to cards: a small label under the product it is talking about. No avatar, no bubble.

### 5. Why this product
Each card shows its match reasons as small tags: "Nike logo detected", "within budget", "4.3★ from 12k". Hovering highlights which part of the query each one answers. These come from code, are always true, and are on screen before the note begins.

### 6. More like this, as a physical gesture
Pressing "more like this" lifts the card to the top as an anchor. The grid rearranges around it by similarity. Follow-up text then applies to the anchor: "but in blue". Dragging a card into the search bar could do the same.

### 7. Image drop anywhere
Dropping a photo onto the page turns it into a round anchor thumbnail beside the search bar. The detected category appears as a removable chip.

### 8. Voice as a waveform in the bar
The microphone turns the search bar into a live waveform, and words appear as they are recognised. When speech stops, the same dissolve-into-chips animation plays.

### 9. Compare tray
Selecting two to four cards slides them into a tray where they line up as columns with rows of attributes. Differences are highlighted. Qwen's comparison appears as a single verdict line at the top.

### 10. Relaxation shown honestly
When the backend loosens a filter, the affected chip changes visibly, for example the budget chip shows "₹3,000 → ₹3,450", with a one-line reason. This makes a limitation look like transparency.

### 11. Clarifying chips instead of questions
For a vague request, show a broad grid immediately, with three or four tappable choices above it: "Men / Women", "Under ₹2,000 / ₹2,000–5,000 / Above". One tap narrows. No typed back-and-forth.

### 12. Timing strip
An optional small footer showing the real time of each stage. For a portfolio audience this is a quiet proof that the system is engineered, not just wrapped.

## Rough layout

```
+------------------------------------------------------------------+
|  [ search bar: text / mic / image drop ]                         |
|  [blue] [jeans] [Nike print] [under ₹3,000 x]      trail: a > b  |
+------------------------------------------------------------------+
|  "Two of these carry the swoosh; the HRX pair is half the price" |
+------------------------------------------------------------------+
|  +------+  +------+  +------+  +------+                          |
|  | card |  | card |  | card |  | card |     compare tray         |
|  | tags |  | tags |  | tags |  | tags |     (slides in)          |
|  +------+  +------+  +------+  +------+                          |
|  +------+  +------+  +------+  +------+                          |
|                                                                  |
|  [cheaper ones] [only cotton] [compare top 3]                    |
+------------------------------------------------------------------+
```

## Motion guidelines to carry into design

- Motion explains a change of state. If nothing changed, nothing moves.
- Cards keep their identity across refinements, so the eye can follow them.
- Keep transitions short: roughly 150–300 ms. Stagger grids by a few tens of milliseconds per card.
- Never block input during an animation. A new query interrupts whatever is playing.
- Respect the reduced-motion setting: replace movement with simple fades.
- On slow connections, placeholder cards appear instantly so the layout never jumps.

## Technical notes for later

| Topic | Note |
|-------|------|
| Stream handling | The app keeps one state object per conversation and applies each event to it. Rendering follows state |
| Shared-element movement | Stable keys per ASIN let a layout animation library move surviving cards |
| Images | Loaded from Amazon's image URLs with fixed aspect-ratio boxes, lazy below the fold |
| Cards without a photo | Some products have no image, and for books, grocery and digital goods the image matters little. The card then shows a drawn tile: the title in large type, author or brand under it, a background color per group. It must look intended, not broken |
| Card shape per group | The same card frame, different facts on it: fashion shows the photo large; a laptop shows three specs; a book shows author, format and pages; grocery shows pack size and price per kg; a gift card shows its value |
| Voice | The browser's built-in speech recognition where available; hide the microphone where it is not |
| Uploads | Resized in the browser to about 384 px before sending |
| Accounts | None. Cartly runs locally for one person; history is kept in a local file and can be cleared |

## What this asks of the backend

All of these are already in the plan. Listed so they are not lost.

- Named, staged events with real timings.
- The parsed filters returned in a form that maps back to words in the query (character positions), so the dissolve animation knows which word becomes which chip.
- Stable product IDs across refinements.
- Match reasons per card.
- Relaxation steps reported explicitly.
- Any turn replayable from a saved query plan, so the refinement trail can jump back.

## Page templates (visual spec)

This section describes every page as a picture. Each page has the same parts: purpose, canvas size, layout, what is on screen with real example text, how it moves, and a self-contained **image prompt** that can be pasted into any image generator to see a mock. The prompts repeat the palette and type on purpose, so each one works alone.

### The experience in one paragraph

The user lands on a catalog home that already looks like a shop: big category tiles, trending rows, deals. The search bar sits at the top centre. When they focus it, a small assistant presence wakes up inside the bar with a soft glow and offers help ("Tell me what you're looking for, the way you'd tell a friend"). When they search, the home page does not get replaced by a new page. It **morphs**: the bar glides to the top, the hero folds away, the sentence dissolves into filter chips, and the page splits into a results canvas on the right and a conversation rail on the left. From then on the user scrolls products and talks in the same view. Every follow-up ("only Nike", "cheaper") transforms the grid in place, and the conversation stays beside it like a running margin, never a wall of bubbles.

### Design tokens

#### Colour: light theme (default)

| Token | Hex | Use |
|-------|-----|-----|
| `canvas` | `#F7F4EE` | Page background, warm off-white like paper |
| `surface` | `#FFFFFF` | Cards, search bar, panels |
| `surface-sunk` | `#EFEAE1` | Conversation rail background, input wells |
| `ink` | `#1A1814` | Main text, near-black with warmth |
| `ink-muted` | `#6B655B` | Secondary text, metadata |
| `line` | `#E2DCD0` | Hairline borders, dividers |
| `accent` | `#E8743B` | Marigold orange: primary buttons, active chips, assistant glow |
| `accent-soft` | `#FBE3D3` | Chip backgrounds, highlights |
| `indigo` | `#3D3F99` | Links, the assistant's own text accent, focus rings |
| `indigo-soft` | `#E4E4F6` | Assistant note background |
| `success` | `#2F8F5B` | "Within budget", in stock |
| `warning` | `#C98A12` | Relaxed filter, price above budget |
| `danger` | `#C2412D` | Errors, out of stock |

#### Colour: dark theme

| Token | Hex |
|-------|-----|
| `canvas` | `#121110` |
| `surface` | `#1C1A18` |
| `surface-sunk` | `#171513` |
| `ink` | `#F2EEE7` |
| `ink-muted` | `#A29B90` |
| `line` | `#2E2B27` |
| `accent` | `#F08A50` |
| `accent-soft` | `#3A2418` |
| `indigo` | `#8E91F0` |
| `indigo-soft` | `#22234A` |

#### Assistant glow

The assistant has no avatar or face. Its presence is a slow gradient ring: marigold `#E8743B` to indigo `#3D3F99` to soft pink `#E9A6C0`, rotating once every 6 seconds, blurred 12 px, at 60% opacity. The same gradient shows as a 2 px line under the search bar while it is working.

#### Typography

| Role | Font | Size / line height | Weight |
|------|------|--------------------|--------|
| Display (hero headline) | Fraunces (serif, soft optical) | 56 / 60 px desktop, 36 / 40 mobile | 500 |
| Section heading | Fraunces | 28 / 34 px | 500 |
| Assistant note | Fraunces italic | 18 / 26 px | 400 |
| UI text, card titles | Inter | 15 / 22 px | 500 |
| Body, chat messages | Inter | 15 / 24 px | 400 |
| Small, metadata, tags | Inter | 12 / 16 px | 500, letter-spacing +0.2 px |
| Price | Inter Tight | 18 / 22 px | 700 |
| Timing strip, numbers | JetBrains Mono | 12 / 16 px | 400 |

All from Google Fonts. Indian rupee sign `₹` renders in Inter.

#### Size, spacing and shape

| Thing | Value |
|-------|-------|
| Desktop frame | 1440 × 900 px, content max width 1280 px |
| Laptop frame | 1280 × 800 px |
| Tablet frame | 834 × 1194 px |
| Phone frame | 390 × 844 px |
| Grid | 12 columns, 24 px gutter desktop; 4 columns, 16 px gutter phone |
| Spacing scale | 4, 8, 12, 16, 24, 32, 48, 64, 96 px |
| Corner radius | Cards 16 px, chips 999 px (pill), search bar 28 px, panels 20 px, buttons 12 px |
| Shadow (rest) | `0 1px 2px rgba(26,24,20,0.06), 0 4px 12px rgba(26,24,20,0.04)` |
| Shadow (lifted) | `0 8px 32px rgba(26,24,20,0.12)` |
| Product card | 296 px wide desktop, image box 4:5, 16 px padding below image |
| Search bar | 720 px wide on home, 56 px tall; 560 px and 48 px once docked |
| Conversation rail | 380 px wide desktop, full height below header |

#### Motion

| Move | Duration | Curve |
|------|----------|-------|
| Hover lift on card | 150 ms | ease-out |
| Chip fly-out from sentence | 280 ms, 40 ms stagger | spring, stiffness 400, damping 30 |
| Home-to-results morph | 450 ms | cubic-bezier(0.22, 1, 0.36, 1) |
| Card enter | 220 ms, 30 ms stagger, top-left first | ease-out, from 8 px below + fade |
| Card reorder on refinement | 300 ms | shared-layout spring |
| Card exit | 180 ms | shrink to 92% + fade |
| Assistant note writing | about 30 ms per word | linear |
| Rail open / close | 320 ms | spring |

Reduced motion: every move above becomes a 120 ms fade.

---

### Page 1. Catalog home (desktop)

**Purpose.** First impression. Must look like a real, rich shop before the user types anything, so the assistant feels like a bonus, not the only way in.

**Canvas.** 1440 × 900, scrolls to about 3200 px tall.

**Layout, top to bottom.**

1. **Header, 72 px, sticky.** Left: "cartly" wordmark in Fraunces 24 px, lowercase, ink colour, followed by a small marigold dot: `cartly•`. Centre: empty at the top of the page (the search bar lives in the hero). Right: "Categories", "Deals", "Saved" text links in Inter 14 px, a heart icon, a round 32 px profile avatar. Background `canvas` with 80% opacity and a 12 px backdrop blur once scrolled.
2. **Hero, 420 px.** Centred headline in Fraunces 56 px: "Shop the way you talk." Under it, Inter 17 px muted: "Describe it, show it, or say it. Cartly finds it." Under that, the **big search bar**: 720 × 56 px, white, 28 px radius, lifted shadow, placeholder text cycling every 3 s in muted ink: "blue running shoes under ₹3,000…", "a gift for my dad who likes cooking…", "kurta for a wedding, not too shiny…". Inside the bar on the right: a camera icon, a microphone icon, and a round marigold search button with an arrow. Behind the hero: very soft, blurred blobs of marigold and indigo at 15% opacity, drifting slowly.
3. **Quick chips row, under the bar.** Five pill chips in `accent-soft` with ink text: "Diwali gifts", "Work from home setup", "Monsoon essentials", "Under ₹999", "Trending in Mumbai".
4. **Category tiles, 2 rows × 6.** 196 × 220 px each, 16 px radius. Each has a product cut-out photo on a pastel background (tile backgrounds rotate through peach `#FBE3D3`, lavender `#E4E4F6`, sage `#DDEBDD`, sand `#F1E6CF`, sky `#DCEAF4`, blush `#F6DDE4`) with the category name in Inter 15 px semibold at the bottom left: Fashion, Electronics, Home & Kitchen, Beauty, Books, Sports, Toys, Grocery, Footwear, Watches, Furniture, Gift Cards.
5. **"Trending now" row.** Section heading in Fraunces 28 px, a "See all →" link right. Horizontal scroll of product cards (see card spec below), 5 visible, arrows on the edges.
6. **Editorial banner, 360 px tall, full content width.** Split: left half a lifestyle photo (a person in a sunlit Indian living room with a laptop), right half on `indigo` background with white Fraunces 36 px: "Not sure what you need?" and Inter 16 px: "Ask Cartly. It shows you products while you talk." and a white pill button "Try asking".
7. **"Deals under ₹1,999" row.** Same as trending, cards show a small marigold "-35%" badge.
8. **"Picked for you" grid**, 4 columns × 2 rows (shown only when signed in; otherwise "Popular this week").
9. **Footer.** `surface-sunk` background, four link columns in Inter 13 px muted, and the timing strip idea as a tiny mono line: "search median 0.8s · 1.2M products".

**Product card (used everywhere).** White, 16 px radius, rest shadow. Image box 4:5 with the product on a light grey `#F3F1EC` backdrop. Under it: brand in 12 px muted caps ("PUMA"), title in Inter 15 px two lines max ("Velocity Nitro 2 Men's Running Shoes"), rating line "★ 4.3 · 12k" in 12 px, price row "₹2,799" bold plus "₹4,999" struck through muted plus "44% off" in success green. Top-right of image: a heart button, 32 px round, white at 90%. On hover: lifts 4 px, shadow becomes lifted, a "More like this" pill fades in at the bottom of the image.

**Scroll behaviour.** As the user scrolls past the hero, the big search bar shrinks and docks into the header centre (560 × 44 px). It is always one click away.

**Image prompt.**
> High-fidelity desktop web UI mockup, 1440×900, for an Indian e-commerce site called "cartly". Warm off-white paper background #F7F4EE, near-black warm text #1A1814, marigold orange accent #E8743B, deep indigo secondary #3D3F99. Top: slim header with lowercase serif wordmark "cartly•" on the left and text links "Categories, Deals, Saved" plus a heart and round avatar on the right. Centre hero: large soft serif headline "Shop the way you talk." with a smaller grey sans subline "Describe it, show it, or say it. Cartly finds it." Below it a wide white pill-shaped search bar with a soft shadow, placeholder "blue running shoes under ₹3,000…", camera and microphone icons and a round orange arrow button. Under the bar a row of pale peach pill chips: "Diwali gifts", "Work from home setup", "Under ₹999". Below that a grid of 12 rounded category tiles with product cut-out photos on pastel backgrounds (peach, lavender, sage, sand, sky blue, blush) labelled Fashion, Electronics, Home & Kitchen, Beauty, Books, Sports. Then a "Trending now" row of white product cards with brand, title, star rating, rupee price and a green discount. Faint blurred orange and indigo glow blobs behind the hero. Typography: Fraunces serif headlines, Inter UI text. Clean, editorial, airy, premium, Dribbble-quality, no lorem ipsum.

---

### Page 2. Home, assistant wakes (search focused)

**Purpose.** The moment the AI shows up. It should feel alive and welcoming but stay inside the search bar; nothing pops up in a corner.

**Canvas.** 1440 × 900, same page as Page 1, state change only.

**What changes when the bar is focused.**

- The rest of the page dims to 40% and blurs 4 px. The bar grows from 720 to 800 px wide and from 56 to 64 px tall.
- The **assistant glow ring** appears around the bar: the rotating marigold-indigo-pink gradient border, 2 px, with a soft outer bloom.
- A **help panel** unfolds downward from the bar, attached to it (the bar and panel become one white card, 800 px wide, about 360 px tall, 28 px radius on the outside corners).
- Inside the panel, top line, in Fraunces italic 18 px, typed out word by word: *"Hi! Tell me what you're after, the way you'd tell a friend."*
- Under it, a small sparkle glyph (four-point star, gradient fill, pulsing gently) at the start of the line, standing in for an avatar.
- **Three starter cards** in a row inside the panel, each 236 × 96 px, `surface-sunk` background, 14 px radius: "🎁 Find a gift" with "for someone who has everything", "👟 Describe a look" with "like 'white sneakers, minimal'", "📷 Search with a photo" with "drop or paste an image". (Emoji are allowed here only, as soft illustrations.)
- **Recent searches** list below, 3 rows, each with a clock icon and muted text: "black kurta for office", "air fryer under ₹5,000", "lego for 8 year old". Each row has an × on the right.
- Bottom of the panel, tiny muted hint: "Enter to search · Shift+Enter for a new line · / to focus".

**As the user types.** The starter cards fade out and are replaced by **live interpretation**: under the typed text, ghost chips appear as words are recognised ("blue" becomes a faint blue chip, "under ₹3,000" becomes a faint budget chip) at 50% opacity, showing understanding before the user even presses Enter. Category suggestions appear as rows: "in Running Shoes", "in Sports Shoes".

**Motion.** Bar grows in 200 ms. Glow fades in 300 ms then rotates continuously. Panel unfolds with a spring (height from 0, content fades in 60 ms after). Greeting types out at 30 ms per word.

**Image prompt.**
> Desktop web UI mockup 1440×900, Indian shopping site "cartly", warm off-white background #F7F4EE dimmed and slightly blurred behind a focused search experience. In the upper centre, a large white rounded search card 800px wide: the search input at the top with a glowing animated gradient border (marigold orange #E8743B to indigo #3D3F99 to soft pink #E9A6C0, soft bloom). Inside, a small gradient four-point sparkle icon and an italic serif greeting: "Hi! Tell me what you're after, the way you'd tell a friend." Below it three soft beige rounded starter cards in a row: "Find a gift — for someone who has everything", "Describe a look — like 'white sneakers, minimal'", "Search with a photo — drop or paste an image". Below those a list of recent searches with clock icons: "black kurta for office", "air fryer under ₹5,000". Tiny grey keyboard hint at the bottom. Elegant, calm, magical but restrained AI assistant feel, Fraunces serif and Inter sans, premium product design, soft shadows.

---

### Page 3. The morph (searching, mid-transition)

**Purpose.** The signature moment: home turns into results without a page load. This frame is a snapshot about 300 ms into the transition, useful for showing motion in a still.

**Canvas.** 1440 × 900.

**What is on screen.**

- The search bar is gliding up and left into the header, already 560 px wide.
- The user's sentence "blue running shoes under 3000 with good cushioning" is still visible in the bar, but four phrases are **lifting out** of it as glowing chips, mid-flight down to a chip row: `blue` (chip with a small blue colour dot), `running shoes` (category chip), `under ₹3,000` (budget chip, marigold), `good cushioning` (feature chip, indigo outline). The words they left behind are faded in the bar.
- The hero headline and category tiles are folding down and fading (60% opacity, 20 px lower, slightly scaled down).
- On the left, the **conversation rail** is sliding in from the left edge, `surface-sunk` background, with the user's message at the top in a small right-aligned ink-on-white pill.
- On the right, a 3 × 2 grid of **skeleton cards** shimmering (light sweep from left to right, `#EFEAE1` to `#F7F4EE`).
- The 2 px gradient progress line runs under the bar, with a small label "understanding…" in mono 12 px that is changing to "searching…".

**Image prompt.**
> Motion-design still of a web app transitioning, 1440×900, warm off-white #F7F4EE. A search bar sliding up into the header contains the sentence "blue running shoes under 3000 with good cushioning"; four phrases are floating out of it as glowing pill chips mid-air, travelling down into a filter row: "blue" with a blue dot, "running shoes", "under ₹3,000" in marigold orange #E8743B, "good cushioning" with an indigo #3D3F99 outline. Faint motion trails behind the chips. A thin animated gradient line under the bar with tiny monospace text "searching…". Behind, the previous home page hero and category tiles are fading and sinking away. On the left a beige side panel slides in with a small user message pill. On the right a grid of shimmering skeleton product cards. Dynamic, smooth, elegant UI animation frame, slight motion blur, premium.

---

### Page 4. Results with conversation (the main view)

**Purpose.** Where users spend most of their time. Products are the hero; the conversation sits beside them so talking and browsing happen together.

**Canvas.** 1440 × 900; the grid scrolls, the rail does not.

**Layout.**

```
+--------------------------------------------------------------------------------+
| cartly•   [ blue running shoes under 3000…          📷 🎙 ➜ ]     Saved  (o)   |  72 px header
+---------------------------+----------------------------------------------------+
| CONVERSATION RAIL 380 px  | [blue ×] [running shoes ×] [under ₹3,000 ×]        |  chip row
|                           | [good cushioning ×]  + add filter    Sort: Relevance|
|        (you) blue running |----------------------------------------------------|
|        shoes under 3000…  | ✦ "Most cushioned picks here are Puma and HRX;     |  assistant note
|                           |   the ASICS pair is ₹200 over but worth a look."   |
| ✦ Found 48. Showing the   |----------------------------------------------------|
|   most cushioned first.   | +-------+ +-------+ +-------+ +-------+           |
|   [Men] [Women]           | | card  | | card  | | card  | | card  |           |  4-column grid
|                           | | tags  | | tags  | | tags  | | tags  |           |
|                           | +-------+ +-------+ +-------+ +-------+           |
|                           | +-------+ +-------+ +-------+ +-------+           |
|                           |                                                    |
| [cheaper] [only Nike]     |                                                    |
| [compare top 3]           |                                                    |
| +-----------------------+ |                                                    |
| | Ask or refine…   🎙 ➜ | |                                                    |
| +-----------------------+ |                                                    |
+---------------------------+----------------------------------------------------+
| understood 0.3s · searched 0.5s · wrote 2.1s                                   |  timing strip
+--------------------------------------------------------------------------------+
```

**Conversation rail (left, 380 px).**

- Background `surface-sunk`, 1 px `line` border on the right.
- **Not bubbles in a column.** User turns are small right-aligned pills, white, ink text, 14 px. Assistant turns are left-aligned plain text in Inter 15 px with the gradient sparkle ✦ in front, no box. This keeps it light, like notes in a margin.
- Assistant turns can include **inline chips** you can tap ("Men", "Women", "Under ₹2,000") and **mini product refs**: a 40 px thumbnail + name in a small row that, when hovered, highlights that card in the grid with a marigold outline. That link between rail and grid is the key "integrated" feel.
- Under the latest assistant turn: **suggestion chips** in `accent-soft`: "cheaper ones", "only Nike", "compare top 3", "show in white".
- At the bottom, a **follow-up input**: white, 48 px, 24 px radius, placeholder "Ask or refine…", mic and send icons. This is the second way in; the header bar also works.
- A collapse handle (chevron) on the rail's right edge. Collapsed, the rail becomes a 56 px strip with the sparkle icon and an unread dot, and the grid widens to 5 columns.

**Results canvas (right).**

- **Chip row**: the parsed filters as removable pills (× on each), "+ add filter" ghost button, and a "Sort: Relevance ▾" dropdown on the far right. A chip that was relaxed shows its change: "under ₹3,000 → ₹3,450" in warning amber with a tiny info icon.
- **Refinement trail** under the chips (appears after the second turn): `running shoes › under ₹3,000 › only Nike`, small muted text, each step clickable.
- **Assistant note**: one or two lines, Fraunces italic 18 px, on a very light `indigo-soft` strip with a 3 px indigo left border, typed word by word. It can reference products by name, and those names are underlined; hovering one highlights its card.
- **Grid**: 4 columns of product cards (spec under Page 1) plus **match-reason tags** under the price: tiny pills like "✓ within budget" (success), "cushioned midsole", "4.3★ from 12k". The top card may carry a small "Best match" ribbon in marigold.
- **Infinite scroll**: more cards load as you near the bottom; skeletons appear first so nothing jumps.

**Scroll behaviour.**

- Scrolling the grid keeps the header, chip row and rail fixed. The assistant note collapses to a single truncated line once you scroll past it, and expands again on hover.
- Scrolling inside the rail scrolls the conversation only.
- On scroll up, a "Back to top" pill fades in at the bottom right of the grid.

**Motion on a follow-up ("only Nike").** The user's pill appears in the rail. The `Nike` chip flies from the rail input to the chip row. Cards that are not Nike shrink and fade; Nike cards that were already there slide to fill gaps; new Nike cards fade in. The note rewrites itself. The trail gains a step. Nothing scrolls the user away from where they were.

**Image prompt.**
> High-fidelity desktop UI mockup 1440×900 of an AI-powered Indian shopping results page, brand "cartly". Warm off-white background #F7F4EE, dark warm text #1A1814, marigold orange accent #E8743B, indigo #3D3F99. Slim header with lowercase serif wordmark and a compact white pill search bar containing "blue running shoes under 3000". Left: a 380px beige side panel (#EFEAE1) acting as a conversation rail — a small white right-aligned user message pill, then assistant replies as plain text with a small gradient sparkle icon, no chat bubbles: "Found 48. Showing the most cushioned first." with tappable chips "Men" and "Women", and a mini product reference row with a thumbnail; at the bottom pale orange suggestion chips "cheaper ones", "only Nike", "compare top 3" and a rounded input "Ask or refine…". Right: a filter chip row "blue ×", "running shoes ×", "under ₹3,000 ×", "good cushioning ×" and a "Sort: Relevance" dropdown; below it a pale indigo strip with an italic serif note "Most cushioned picks here are Puma and HRX; the ASICS pair is ₹200 over but worth a look."; then a 4-column grid of white rounded product cards showing blue running shoes on light grey backdrops, brand names (PUMA, HRX, ASICS, NIKE), titles, star ratings, rupee prices with green discounts, and tiny tag pills like "✓ within budget", "cushioned midsole". One card has a marigold "Best match" ribbon and an orange outline because its mini reference is hovered in the side panel. Tiny monospace timing strip at the bottom "understood 0.3s · searched 0.5s · wrote 2.1s". Clean, editorial, premium, Fraunces + Inter typography.

---

### Page 5. Product detail (sheet over the canvas)

**Purpose.** Show one product fully without losing the search. It opens as a large sheet over the results, not a new page, so closing it drops you back exactly where you were.

**Canvas.** 1440 × 900. The results page stays visible but dimmed at the edges.

**Layout.**

- Sheet: 1080 × 820 px, centred, 20 px radius, white, lifted shadow. The card you clicked **expands** into it (shared-element transition: its image grows into the gallery).
- **Left 55%: gallery.** Main image 4:5 on `#F3F1EC`, thumbnails in a vertical strip on the far left (5 × 72 px). Zoom on hover.
- **Right 45%: info.** Brand in 12 px caps muted, title in Fraunces 28 px, rating "★ 4.3 (12,481 ratings)", price block: "₹2,799" in 32 px bold, "M.R.P. ₹4,999" struck, "44% off" green. Size selector as pill buttons (UK 6–11), colour swatches as 28 px circles. Primary button "View on Amazon ↗" in marigold, full width, 52 px tall, and a secondary "♡ Save" outline button.
- **"Why this matches" box**: `indigo-soft` panel listing the match reasons with check icons: "Blue colourway", "Under your ₹3,000 budget", "Reviewers mention cushioning 340 times".
- **"Ask about this"**: a small input inside the sheet ("Is this good for flat feet?") with the sparkle icon. The answer appears right under it, and the same exchange is mirrored in the main rail.
- **Key specs** as a two-column table, **review highlights** as three short quote cards, and a "More like this" horizontal row at the bottom.
- Close button (×) top right, and Esc closes.

**Image prompt.**
> Desktop UI mockup 1440×900: a large white rounded product detail sheet floating over a dimmed shopping results page, warm off-white #F7F4EE. Left side: big photo of a blue PUMA running shoe on a light grey backdrop with a vertical strip of thumbnails. Right side: small grey brand "PUMA", serif title "Velocity Nitro 2 Men's Running Shoes", star rating "4.3 (12,481 ratings)", large price "₹2,799" with struck "₹4,999" and green "44% off", UK size pills, colour swatch circles, a full-width marigold orange #E8743B button "View on Amazon ↗" and an outline "Save" button. A pale indigo box titled "Why this matches" with check marks: "Blue colourway", "Under your ₹3,000 budget", "Reviewers mention cushioning 340 times". A small input with a gradient sparkle icon "Ask about this…". Elegant, spacious, premium e-commerce, Fraunces serif headings, Inter body.

---

### Page 6. Compare tray

**Purpose.** Side-by-side choice without leaving the results.

**Canvas.** 1440 × 900.

**Layout.**

- Selecting cards (a checkbox appears on hover, top-left of each card) collects them into a **tray** docked at the bottom: 96 px tall, white, lifted shadow, with thumbnails of the chosen products and a marigold "Compare (3)" button.
- Clicking it raises the tray into a **panel** covering the bottom 75% of the screen: one column per product (2 to 4), product image and price at the top of each column, then rows: Price, Rating, Weight, Cushioning, Drop, Material, Delivery. Differences are highlighted: best value in a row gets a green background tint, worst gets nothing (never red).
- **Verdict line** at the top of the panel in Fraunces italic 20 px with the sparkle: *"For daily 5K runs, the Puma gives the most for the money; the ASICS is softer if your budget stretches."*
- Each column has "Remove" and "View" actions. The conversation rail stays visible on the left; the panel only covers the canvas.

**Image prompt.**
> Desktop UI mockup 1440×900, shopping comparison panel rising from the bottom over a results page, warm off-white #F7F4EE background, beige conversation side panel still visible on the left. The panel is white with rounded top corners and shows three running shoes in columns (PUMA, ASICS, HRX) with product photos and rupee prices at the top, then comparison rows: Price, Rating, Weight, Cushioning, Heel drop, Material, Delivery. The best value in each row is softly tinted green. At the top, an italic serif verdict line with a small gradient sparkle: "For daily 5K runs, the Puma gives the most for the money; the ASICS is softer if your budget stretches." Marigold orange #E8743B accents, indigo #3D3F99 details, clean table, premium editorial design.

---

### Page 7. Search by image

**Purpose.** Drag a photo anywhere and search with it.

**What it looks like.**

- While dragging a file over the page, the whole window shows a dashed marigold border inset 16 px and a centred message in Fraunces 32 px: "Drop to find things like this". Background tints to `accent-soft` at 50%.
- After dropping: the image shrinks into a **64 px round anchor thumbnail** that sits at the left end of the search bar, with a small × badge. A chip "detected: sneakers" appears in the chip row. The rail says: *"Looks like white low-top sneakers. Want them in a specific colour or budget?"* with chips "Under ₹2,000", "Same brand", "Any colour".
- Results load as on Page 4.

**Image prompt.**
> Desktop web UI 1440×900, a user is dragging a photo of white sneakers onto a shopping site; the whole page has a dashed marigold orange #E8743B border inset from the edges and a soft peach tint, with a large serif message in the centre "Drop to find things like this" and a small floating photo thumbnail under the cursor. Warm off-white #F7F4EE base, dimmed product grid visible behind. Elegant, minimal, premium.

---

### Page 8. Voice search

**What it looks like.**

- Tapping the mic turns the search bar into a **live waveform**: thin vertical bars in the assistant gradient, reacting to sound, across the full bar width.
- Recognised words appear above the waveform in Inter 18 px as they are heard, the newest word slightly brighter.
- A red 8 px recording dot pulses at the left, a "Tap to stop" label at the right.
- When speech stops, the waveform flattens into a line and the same dissolve-into-chips animation from Page 3 plays.

**Image prompt.**
> Close-up UI mockup of a wide white pill-shaped search bar on a warm off-white page, the bar filled with a live audio waveform of thin vertical bars coloured in a marigold-to-indigo-to-pink gradient, a small pulsing red recording dot on the left, "Tap to stop" in small grey text on the right, and the spoken words appearing above it: "a gift for my sister who loves pottery". Soft glow around the bar. Minimal, elegant, premium AI voice input.

---

### Page 9. Category page (browse without asking)

**Purpose.** Classic browsing for users who do not want to talk. The assistant stays available but quiet.

**Canvas.** 1440 × 900, scrolls.

**Layout.**

- **Category hero, 240 px:** category name in Fraunces 44 px ("Footwear"), a one-line description, and a wide lifestyle image on the right half with a soft fade into the background.
- **Sub-category chips** row: "Running", "Sneakers", "Formal", "Sandals", "Kids", "Ethnic".
- **Left filter sidebar, 260 px:** collapsible groups (Price range slider with ₹ labels, Brand checkboxes with counts, Size pills, Colour swatches, Rating, Discount). Sticky while scrolling.
- **Grid, 4 columns**, same product cards.
- **Floating assistant pill**, bottom right, 52 px tall: sparkle icon + "Ask about footwear". Clicking it opens the conversation rail from the left with the current category already applied as a chip, so the user can switch from browsing to talking without starting over.

**Image prompt.**
> Desktop e-commerce category page mockup 1440×900, brand "cartly", warm off-white #F7F4EE. Top: large serif heading "Footwear" with a short grey description and a lifestyle photo of sneakers on the right fading into the background. A row of pill chips: Running, Sneakers, Formal, Sandals, Kids, Ethnic. Left sticky filter sidebar with a rupee price slider, brand checkboxes with counts, size pills and colour swatches. Main area: 4-column grid of white rounded product cards with shoes, prices in ₹ and green discounts. Bottom-right floating white pill with a gradient sparkle icon "Ask about footwear". Marigold orange #E8743B and indigo #3D3F99 accents, Fraunces + Inter, clean premium design.

---

### Page 10. Saved, history and account

**Layout.**

- Header as usual. Page title "Saved" in Fraunces 36 px with tabs under it: "Products", "Searches", "Collections".
- **Products tab:** grid of saved cards with a "price dropped ₹300" green badge where it applies.
- **Searches tab:** each past conversation is a **row card**: the refinement trail as the title (`running shoes › under ₹3,000 › only Nike`), a strip of 4 tiny product thumbnails, the date, and a "Resume" button that reopens Page 4 in that exact state.
- **Collections:** user-made boards, each a 2×2 thumbnail mosaic with a name ("Wedding outfit", "New flat").
- **Account** (from the avatar menu): a simple centred 560 px column: name, email, Google sign-in status, theme toggle (Light / Dark / System), language (English / Hindi), "Delete my data" in danger text. Signed-out users see a soft card: "Sign in to save across devices. Everything works without it."

**Image prompt.**
> Desktop UI mockup 1440×900, "Saved" page of a shopping app, warm off-white #F7F4EE, serif page title "Saved" with tabs Products / Searches / Collections, "Searches" tab active. A list of white rounded row cards, each showing a breadcrumb-style trail as its title like "running shoes › under ₹3,000 › only Nike", a strip of four tiny product thumbnails, a date in grey and a marigold orange #E8743B "Resume" button. Calm, organised, premium, Fraunces + Inter.

---

### Page 11. Empty, relaxed and error states

These are small frames inside Page 4, but each needs its own look.

| State | What shows |
|-------|------------|
| **No results** | Grid area replaced by a centred illustration (a simple line drawing of an empty shopping bag with a tiny sparkle), Fraunces 24 px "Nothing matched all of that.", Inter muted "Try loosening one filter:", and the chips that are blocking results shown as buttons with "remove" on each |
| **Relaxed filter** | Results show normally; the budget chip is amber with "₹3,000 → ₹3,450"; the note says "Nothing under ₹3,000 had real cushioning, so I went up a little." |
| **Vague query** ("shoes") | Broad grid shows immediately; above it a row of clarifying choice groups: "For: Men / Women / Kids" and "Use: Running / Casual / Formal", each a segmented pill control |
| **Slow network** | Skeleton cards immediately, the progress line keeps moving, the rail shows "Still looking…" in muted italic after 3 s |
| **Error** | Small banner above the grid in `danger` at 10% background: "Couldn't reach the catalog. Retry" with a retry button. The previous results stay visible underneath |

**Image prompt (no results).**
> UI mockup of an empty-state area in a shopping results page, warm off-white #F7F4EE: centred simple line illustration of an empty paper shopping bag with a tiny gradient sparkle, serif heading "Nothing matched all of that.", grey line "Try loosening one filter:", and three pill buttons below in pale orange: "under ₹500 — remove", "silk — remove", "same-day delivery — remove". A beige conversation side panel visible on the left. Friendly, calm, premium.

---

### Page 12. Phone versions

**Canvas.** 390 × 844.

**Home (phone).**
- Header 56 px: wordmark left, heart and avatar right.
- Headline Fraunces 36 px "Shop the way you talk." left-aligned, search bar full width minus 16 px gutters, 52 px tall.
- Quick chips scroll sideways. Category tiles in a 3-column grid of 112 px squares. Trending row scrolls sideways with 2.3 cards visible.
- Bottom tab bar, 64 px: Home, Categories, Ask (centre, raised round marigold button with the sparkle), Saved, Profile.

**Results with conversation (phone).**
- The rail cannot sit beside the grid, so the conversation becomes a **bottom sheet** with three heights: peek (88 px: the latest assistant line + input), half (50% of screen: recent turns + suggestion chips), full (the whole conversation).
- Above it, the grid is 2 columns of cards, 171 px wide. Chip row scrolls sideways under a compact header search bar.
- Dragging the sheet up dims the grid slightly; dragging it down returns full attention to products. Tapping a mini product ref in the sheet collapses the sheet to peek and scrolls the grid to that card with a marigold pulse.
- The assistant note sits as one line above the grid, tap to expand.
- Compare tray becomes a full-screen sheet with horizontal swipe between products and a sticky attribute column.

**Image prompt.**
> Mobile app UI mockup, iPhone frame 390×844, Indian shopping app "cartly", warm off-white #F7F4EE. Top: compact header with a pill search bar "blue running shoes under 3000" and a horizontally scrolling row of filter chips. Middle: a 2-column grid of white rounded product cards with blue running shoes, rupee prices and green discounts, a one-line italic serif assistant note above the grid. Bottom: a rounded white bottom sheet pulled to half height with a grab handle, showing an assistant reply with a small gradient sparkle "Found 48. Want only cushioned ones?", pale orange suggestion chips "cheaper", "only Nike", "compare", and an input "Ask or refine…" with a mic icon. Marigold orange #E8743B and indigo #3D3F99 accents, Fraunces + Inter, smooth, premium, modern.

---

### Page map and how they connect

```
                 +----------------+
                 |  1. Home       |----scroll----> trending, deals, categories
                 +----------------+
                   |  focus bar          | click category
                   v                     v
          +-------------------+    +-------------------+
          | 2. Assistant wakes|    | 9. Category page  |
          +-------------------+    +-------------------+
                   |  Enter              | "Ask about footwear"
                   v                     |
          +-------------------+          |
          | 3. Morph          |          |
          +-------------------+          |
                   v                     v
          +--------------------------------------+
          | 4. Results + conversation rail       |<---- 7. image drop, 8. voice
          +--------------------------------------+
             | click card     | select 2-4     | no results / relaxed
             v                v                v
     +--------------+  +--------------+  +----------------+
     | 5. Detail    |  | 6. Compare   |  | 11. States     |
     |    sheet     |  |    panel     |  +----------------+
     +--------------+  +--------------+
             | save
             v
     +--------------+
     | 10. Saved    |----"Resume"----> back to 4 in that state
     +--------------+
```

Every arrow above is a transition on the same page, except Saved and Account, which are real routes. The user never sees a full white page reload between home and results.

### Tips for using the prompts

- Paste one prompt at a time. Ask for "UI mockup, flat screenshot, no device frame" for desktop and "inside a phone frame" for mobile.
- If the generator adds gibberish text, add "all text legible and in English" to the end.
- For a consistent set, generate Page 1 first, then add "same visual style as the previous image" to later prompts.
- Image generators are bad at exact hex colours. If colours drift, describe them in words too: "warm paper white, marigold orange, deep indigo".

## Open questions for the design session

The page templates above propose an answer for each; these stay open until the design session confirms them.

1. Dark, light, or both? *Proposed: both, light by default, with a System option.*
2. Desktop-first or phone-first? The compare tray and the trail behave differently on a narrow screen. *Proposed: desktop-first for the portfolio, with the rail becoming a bottom sheet on phones (Page 12).*
3. How much of the pipeline should be visible by default: only the chips, or the timing strip too? *Proposed: chips always, timing strip as a small footer line.*
4. Does the note sit above the grid or attach to the top card? *Proposed: above the grid, with product names in it linked to their cards.*
5. What happens to the canvas on a completely new search: a hard reset, or a transition? *Proposed: a transition; the old cards fade out while skeletons fade in, and the rail keeps the earlier turns above a thin divider.*
6. The principle at the top says "not a chatbot", while Page 4 has a conversation rail. *Proposed reconciliation: the rail is a margin of short notes and chips, never the place products appear; products always live in the canvas.*
