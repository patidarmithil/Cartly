# 02 — Dataset

## What the catalog must have

| Requirement | Why |
|-------------|-----|
| Amazon India listings, prices in ₹ | You are the user. "Under ₹3,000" must mean something real |
| A product link, or an ASIN to build one | A user who likes a product can open it on Amazon |
| A main image URL, **where one exists** | Visual search, image tagging, product cards. Optional: a product without a usable image stays in the catalog and is found through text and keywords |
| Rating and rating count | Ranking quality |
| A category label | Filters, quotas, per-category attributes |
| 18 well-known groups, including books, grocery and digital goods | Laptops, phones, dresses, shoes, kitchen, plus the things people buy most often: books, food, gift cards and software |
| Enough products to sample 100k good ones | Variety without overloading a laptop |
| Description and review text | Richer search text and offline review summaries |

No single public dataset meets every row. The plan is one India catalog as the base, plus a second dataset joined in for text.

## Candidates

| | Dataset | Strength | Gap | Status |
|---|---------|----------|-----|--------|
| A | Kaggle: *Amazon Products Sales Dataset 2023* (lokeshparab). Amazon India, roughly 550k rows in ~140 category files | Clean two-level category (`main_category`, `sub_category`), ₹ prices (`actual_price`, `discount_price`), `image`, `link`, `ratings`, `no_of_ratings` | No description, no reviews. ASIN has to be parsed from the link | Columns recalled from memory. The Kaggle page could not be fetched, so **verify on download** |
| B | Kaggle: [*Amazon India Products 2023 (1.5M Products)*](https://www.kaggle.com/datasets/asaniczka/amazon-india-products-2023-1-5m-products) (asaniczka) | Larger. Its US sister dataset has `asin`, `title`, `imgUrl`, `productURL`, `stars`, `reviews`, `price`, `listPrice`, category, best-seller flag | No description, no reviews. Category quality unknown | Schema assumed from the sister dataset. **Verify on download** |
| C | Hugging Face: [*Amazon Reviews 2023*](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (McAuley Lab). 33 categories, amazon.com | Rich text: `title`, `features`, `description`, `details`, `categories`, hi-res `images`, plus full review text. Keyed by `parent_asin` | US store, USD prices | Verified from the dataset card |
| D | Kaggle: [*Amazon India Multi-Category Product Dataset*](https://www.kaggle.com/datasets/indrajeetbadhel/real-time-amazon-india-product-data) (2026) | Fresh electronics: laptops, phones, headphones, monitors, with ASIN and offers | Electronics only, small | Optional top-up for current laptop and phone models |

## Decision

**Base catalog: A, topped up with B's English-titled rows. D is a freshness top-up for electronics. C supplies books only.**

The first plan joined the India catalog to dataset C by ASIN to borrow its descriptions and reviews. Phase 2 measured the overlap against C's full ASIN index: 0.94% of A and 1.60% of B. **The join is dropped.** Every product from A, B and D keeps its title, price, rating and image, gets a description written in the offline pipeline, and shows its rating and rating count instead of a review summary. Books, which the India datasets do not hold at all, are taken from dataset C and are the only products with real descriptions and review text.

### Picking between A and B

Download both, run one profiling script, and compare:

| Check | Pass mark |
|-------|-----------|
| Rows with a parseable ASIN | > 95% |
| Rows with a ₹ price | > 85% |
| Image URLs that still load (sample 2,000) | > 90% |
| Rows with a rating count | > 60% |
| Category labels map cleanly to the plan below | Subjective, check 20 per category |

A passed every mark and is in English. B failed the rating-count mark and 84% of its titles are Hindi, so it only tops A up. Both are deduplicated by ASIN.

### Where books, grocery and digital goods come from

These three groups were added after the first plan. Their sourcing is less certain than the rest, so it gets its own check in Phase 2.

| Group | First choice | If that fails |
|-------|--------------|---------------|
| Grocery and gourmet | Dataset A. I recall it has a "grocery & gourmet foods" main category with ₹ prices. **Not confirmed**: a web search for the category list returned nothing usable | Dataset B's grocery rows |
| Books | Dataset B, if it carries books with ₹ prices. I do not recall a books category in dataset A | Dataset C's `Books` category. For printed books the ASIN is the ISBN-10, which is the same on amazon.in, so the link still works. The ₹ price is then missing (see below) |
| Digital goods | Dataset B rows for software, gift cards and Kindle e-books | Dataset C's `Kindle_Store`, `Software`, `Gift_Cards` and `Video_Games` categories, again without a ₹ price |

**Missing ₹ price.** A product taken from dataset C alone has a USD price from amazon.com. That number is not converted and shown as an Indian price, because it would be wrong. Such a product gets `price_inr = null` and `price_source = none`. Its card says "see price on Amazon". It is left out whenever the user states a budget, and the interface says so. If more than about a third of a group ends up without a ₹ price, shrink that group and give its quota to the others.

What Phase 2 found: grocery exists in A and B with ₹ prices. Books exist in neither, so about 4,000 come from dataset C with no ₹ price, the one group where a missing price is allowed. Digital goods shrink to about 600 software and gift-card rows from B. Only English-titled rows are used, so stationery shrinks to the few that exist.

## Image roles: the image is optional

The first plan dropped every product without an image. That is no longer the rule. How much an image matters depends on the group, and each group is given one of three roles.

| Role | Meaning | Groups | What the image is used for |
|------|---------|--------|----------------------------|
| `visual` | The look decides the purchase | Clothing, footwear, bags and accessories, jewellery, and the decor part of home | Vision tagging, image vector, image search, the card |
| `supporting` | Specs decide, the look helps | Electronics, appliances, beauty, sports, toys, car and bike, stationery | Lighter vision tagging (color, form), image vector, the card |
| `minimal` | Text decides | Books, grocery, digital goods | The card only. A short read of the cover or pack text where it adds a fact (veg mark, pack size, edition). **No image vector** |

Two separate facts are stored per product:

- `image_role`, copied from the group. It says how the system *uses* images for this kind of product.
- `has_image`, true when a working image URL exists. It says whether this one product *has* one.

A product with `has_image = false` is kept in every group. It has no image vector, so the image search list never returns it, and it is reached through the text and keyword lists. Its card shows a drawn tile (title, author or brand, category color) instead of a photo. In `visual` groups it also takes a small ranking penalty, because a dress nobody can see is a weak result. In `minimal` groups there is no penalty.

For a query such as "money education books", nothing about images is involved at all: the category rule finds `books`, the image search list is switched off, and the text vector matches "money education" to books tagged with the topic `personal finance`. See [11](11-query-cases-by-category.md) for this and other cases.

## Category plan (target 100,000)

India-relevant groups get extra weight: ethnic wear, kitchen appliances, phones, regional-language books, Indian staples.

| Group | Covers | Image role | Target |
|-------|--------|-----------|--------|
| Women's clothing | Dresses, kurtas, sarees, tops, ethnic wear, western wear | visual | 9,000 |
| Men's clothing | Shirts, T-shirts, jeans, trousers, ethnic wear, jackets | visual | 8,000 |
| Footwear | Sports shoes, casual, formal, sandals, for all genders | visual | 7,000 |
| Bags, watches, accessories | Handbags, backpacks, wallets, watches, sunglasses, belts | visual | 5,000 |
| Jewellery | Fashion and traditional jewellery | visual | 3,000 |
| Mobiles and accessories | Smartphones, cases, chargers, power banks | supporting | 6,000 |
| Laptops and computers | Laptops, monitors, keyboards, mice, storage, components | supporting | 7,000 |
| Audio | Headphones, earbuds, speakers | supporting | 4,000 |
| TVs, cameras, wearables | Televisions, cameras, smartwatches, fitness bands | supporting | 4,000 |
| Home and kitchen | Appliances, cookware, storage, decor, furnishings | supporting (decor: visual) | 10,000 |
| Beauty and personal care | Skincare, haircare, makeup, grooming | supporting | 6,000 |
| Sports and fitness | Equipment, sportswear, yoga, cycling | supporting | 4,000 |
| Toys and baby | Toys, games, baby care | supporting | 3,000 |
| Car and bike accessories | Helmets, covers, tools | supporting | 2,000 |
| Stationery and office | Pens, notebooks, desk items | supporting | 2,000 |
| Books | Fiction, self-help, personal finance, exam prep, children's, regional languages | minimal | 9,000 |
| Grocery and gourmet | Staples, snacks, tea and coffee, dry fruits, spices, health foods | minimal | 7,000 |
| Digital goods | Software, gift cards, Kindle e-books, game codes | minimal | 4,000 |
| **Total** | | | **100,000** |

Fashion is now about 32% (it was 40%). It is still the largest block, because visual search is most impressive there. The three `minimal` groups make up 20% of the catalog and show the other half of the system: a search that works well with no picture at all.

## How the 100k is selected

1. **Drop unusable rows.** No ASIN, or a title under three words. In `visual` and `supporting` groups, also no ₹ price. A missing image no longer drops a row.
2. **Deduplicate.** Same ASIN, or near-identical titles within a brand (color and size variants collapse to one representative, with variants recorded). For books, editions of the same title by the same author collapse to one, with formats recorded.
3. **Check images.** Request each image once. A dead link sets `has_image = false`. In `visual` groups, at most 5% of the quota may be image-less, so those groups are still over-sampled. Images are saved at ~384 px for the offline models.
4. **Fill quotas by quality.** Within each group, prefer products with more ratings, then sample the long tail so the catalog is not only best-sellers. A split of roughly 70% popular and 30% long tail keeps variety.
5. **Balance within groups.** Cap any single brand at ~5% of a group and any sub-category at ~25%.
6. **Add books** from dataset C and record `text_source` as `amazon_reviews_2023` for them and `generated` for everything else.

## Unified product record

Every later stage reads and writes this shape. Offline enrichment fills the lower half.

| Field | Type | Source |
|-------|------|--------|
| `asin` | string | Base catalog |
| `title` | string | Base catalog |
| `url` | string | `https://www.amazon.in/dp/<asin>` |
| `image_url` | string or null | Base catalog |
| `has_image` | boolean | Image check in step 3 |
| `image_role` | enum | `visual`, `supporting` or `minimal`, from the group |
| `category_l1`, `category_l2` | string | Mapped from base categories |
| `brand` | string | Parsed from title, then normalised. For books this holds the publisher, and `attrs.author` holds the author |
| `price_inr`, `mrp_inr`, `discount_pct` | number or null | Base catalog |
| `price_source` | enum | `listed_inr` or `none` |
| `rating`, `rating_count` | number | Base catalog |
| `description`, `features` | text | Generated. Dataset C for books |
| `text_source` | enum | `amazon_reviews_2023` or `generated` |
| `colors`, `pattern`, `material`, `gender`, `style`, `occasion` | lists | Rules + vision model |
| `logo_brands`, `image_text`, `graphic` | lists, text | Vision model |
| `attrs` | object | Category-specific: RAM, storage, screen size, heel type, author, pack weight, licence length, and so on |
| `topics`, `audience` | lists | Teacher model, from title and description. Mainly books, grocery and digital goods |
| `caption` | text | Vision model, one sentence |
| `review_summary` | object | Pros, cons, aspect scores. Books only, since no other product has review text |
| `quality_score`, `popularity`, `value_score` | number | Computed |
| `vec_txt`, sparse terms | vectors | Encoders. Every product |
| `vec_img` | vector or absent | Image encoder. Only where `has_image` is true and `image_role` is not `minimal` |

## Prices

Prices are whatever the dataset captured in 2023. They are not live. The interface should label them "price when listed" and the Amazon link shows the current one. This is a known limit of any static dataset and worth one honest line in the project README.

## Legal and ethical note

These are scraped datasets. Amazon's terms restrict scraping, and product images belong to Amazon or its sellers. That is acceptable for a non-commercial portfolio demo that links back to Amazon, hotlinks images instead of rehosting them publicly, and makes no money. It would not be acceptable for a commercial product, which would need Amazon's Product Advertising API. Say this plainly in the README. Do not add affiliate tags.

## Risks

| Risk | Effect | Response |
|------|--------|----------|
| No description or review text outside books | Search text is thinner; "is it good for X" answers rest on title and attributes | Generated descriptions; rating-only display |
| Dead image links | Weaker results in `visual` groups | Over-sample those groups by 30%. Elsewhere the product stays, with `has_image = false` |
| No India source for books or digital goods | Products without a ₹ price | Take them from dataset C with `price_inr = null`, hide them under a budget, shrink the group if over a third lack a price |
| Grocery items are short-lived | Listings from 2023 may be gone | Prefer packaged staples with many ratings; the Amazon link is the source of truth |
| Dataset schemas differ from what is assumed here | Rework in the ingest step | Profile before writing any pipeline code |
| Titles are keyword-stuffed | Noisy text embeddings | Clean titles; embed the generated caption alongside |
| Category labels are inconsistent | Bad filters | Map to our own 18-group plan with a reviewed lookup table |
