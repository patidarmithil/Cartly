# 13 — Data report

Written by `scripts/catalog/s28_select.py` on 2026-10-14. Every number here is counted from `data/catalog/catalog_base.parquet` or from the step reports beside it. Nothing is estimated.

## The catalog

| Measure | Value |
|---------|-------|
| Products | 100,000 |
| With a working image | 100,000 (100.0%) |
| With a ₹ price | 95,910 (95.9%) |
| With at least one rating | 87,160 (87.2%) |
| Titles cut off with `...` in the source | 18,244 (18.2%) |
| With a description from the source | 3,899 (books only) |
| With review text | 3,989 books, 69,951 reviews |

Where the rows come from (`a` = lokeshparab, `b` = asaniczka, `d` = indrajeetbadhel, `c` = Amazon Reviews 2023):

| Source | Products |
|--------|----------|
| `a` | 43,094 |
| `b` | 26,161 |
| `a+b` | 26,000 |
| `c` | 4,000 |
| `d` | 622 |
| `a+b+d` | 64 |
| `b+d` | 52 |
| `a+d` | 7 |

## Counts per group

| Group | Image role | Target | Selected | With image | With ₹ price | 10+ ratings | No ratings | Median price |
|-------|-----------|--------|----------|------------|--------------|-------------|------------|--------------|
| Women's clothing | visual | 10,500 | 10,500 | 100.0% | 100.0% | 82.3% | 4.9% | ₹548 |
| Men's clothing | visual | 9,000 | 9,000 | 100.0% | 100.0% | 77.5% | 13.8% | ₹649 |
| Footwear | visual | 8,000 | 8,000 | 100.0% | 100.0% | 84.8% | 9.4% | ₹1,199 |
| Bags, watches, accessories | visual | 6,000 | 6,000 | 100.0% | 100.0% | 80.9% | 13.5% | ₹749 |
| Jewellery | visual | 3,500 | 3,500 | 100.0% | 100.0% | 74.4% | 21.2% | ₹409 |
| Mobiles and accessories | supporting | 6,500 | 6,500 | 100.0% | 100.0% | 84.5% | 9.0% | ₹299 |
| Laptops and computers | supporting | 7,000 | 7,000 | 100.0% | 100.0% | 40.6% | 49.3% | ₹1,486 |
| Audio | supporting | 5,000 | 5,000 | 100.0% | 100.0% | 84.2% | 9.2% | ₹1,168 |
| TVs, cameras, wearables | supporting | 5,000 | 5,000 | 100.0% | 100.0% | 79.6% | 16.9% | ₹1,599 |
| Home and kitchen | supporting | 12,000 | 12,000 | 100.0% | 100.0% | 85.8% | 6.6% | ₹734 |
| Beauty and personal care | supporting | 6,000 | 6,000 | 100.0% | 100.0% | 73.4% | 17.2% | ₹396 |
| Sports and fitness | supporting | 4,830 | 4,830 | 100.0% | 100.0% | 83.9% | 11.2% | ₹758 |
| Toys and baby | supporting | 3,000 | 3,000 | 100.0% | 100.0% | 87.2% | 5.2% | ₹497 |
| Car and bike accessories | supporting | 2,000 | 2,000 | 100.0% | 100.0% | 81.8% | 10.0% | ₹541 |
| Stationery and office | supporting | 70 | 70 | 100.0% | 100.0% | 58.6% | 15.7% | ₹301 |
| Books | minimal | 4,000 | 4,000 | 100.0% | 0.0% | 100.0% | 0.0% | — |
| Grocery and gourmet | minimal | 7,000 | 7,000 | 100.0% | 99.1% | 74.8% | 10.0% | ₹339 |
| Digital goods | minimal | 600 | 600 | 100.0% | 95.0% | 78.7% | 1.8% | ₹598 |

Largest sub-categories in each group:

| Group | Sub-categories (products) |
|-------|---------------------------|
| Women's clothing | Clothing (2,842), Western Wear (2,625), Ethnic Wear (2,625), Lingerie & Nightwear (1,050), Women's Fashion (472), Dresses & Jumpsuits (394) |
| Men's clothing | T-shirts & Polos (2,250), Shirts (2,208), Jeans (1,668), Men's Fashion (1,303), Innerwear (900), Coats & Jackets (129) |
| Footwear | Sports Shoes (1,735), Casual Shoes (1,682), Sportswear (850), Formal Shoes (809), Men's Shoes (691), Men's Fashion (559) |
| Bags, watches, accessories | Bags & Luggage (1,500), Watches (1,256), Men's Fashion (1,187), Handbags & Clutches (493), Backpacks (168), Amazon Fashion (156) |
| Jewellery | Jewellery (875), Fashion & Silver Jewellery (875), Fashion Jewellery (717), Gold & Diamond Jewellery (553), Girls' Jewellery (84), Men's Jewellery (72) |
| Mobiles and accessories | Cases & Covers (1,625), Screen Guards (1,538), All Electronics (1,263), Mobiles & Accessories (863), Power Banks (514), Mobile Accessories (404) |
| Laptops and computers | All Electronics (1,750), Computers & Accessories (1,185), Computer Accessories (749), External Devices & Data Storage (698), Monitors (617), Memory Cards (495) |
| Audio | Headphones (1,250), Home Entertainment Systems (1,250), Speakers (1,250), All Electronics (936), Home Audio & Theater (232), Earbuds (75) |
| TVs, cameras, wearables | Camera Accessories (1,250), Cameras (764), TV Accessories (615), All Electronics (492), Security Cameras (367), Televisions (289) |
| Home and kitchen | All Appliances (3,000), Heating & Cooling Appliances (1,373), All Home & Kitchen (753), Kitchen & Dining (694), Kitchen & Home Appliances (668), Home Furnishing (645) |
| Beauty and personal care | Beauty & Grooming (1,500), Make-up (1,320), Health & Personal Care (971), Luxury Beauty (537), Personal Care Appliances (509), Skin Care (262) |
| Sports and fitness | Sports, Fitness & Outdoors (1,168), All Sports, Fitness & Outdoors (591), All Exercise & Fitness (487), Football (374), Sportswear (312), Strength Training (266) |
| Toys and baby | Baby Products (725), Baby Bath, Skin & Grooming (602), Toys & Games (550), Nursing & Feeding (437), Diapers (425), Strollers & Prams (190) |
| Car and bike accessories | All Car & Motorbike Products (500), Car Accessories (348), Motorbike Accessories & Parts (313), Car Parts (268), Car & Bike Care (219), Car Electronics (209) |
| Stationery and office | Office Products (43), Craft Materials (27) |
| Books | Literature & Fiction (329), Children's Books (274), Self-Help (274), Business & Money (274), Mystery, Thriller & Suspense (196), Science Fiction & Fantasy (196) |
| Grocery and gourmet | Snack Foods (1,804), Coffee, Tea & Beverages (1,750), Diet & Nutrition (1,468), All Grocery & Gourmet Foods (952), Sports Supplements (490), Grocery & Gourmet Foods (238) |
| Digital goods | Software (506), Gift Cards (94) |

## Images

One 384 px image was requested for each of the 129,971 candidates.

| Result | Candidates |
|--------|------------|
| `ok` | 129,948 |
| `bad_url` | 14 |
| `http_404` | 5 |
| `not_an_image` | 2 |
| `http_400` | 1 |

Files are in `data/images/384/<last two characters of the ASIN>/<asin>.jpg`; the path is in `image_file`.

## Match with Amazon Reviews 2023

0.94% of dataset A's ASINs and 1.6% of dataset B's are in the review dataset, checked against its full index. The join was dropped. Books are taken from that dataset directly and are the only products with a source description and review text.

## What was dropped

Starting point: 1,926,660 products after merging A, B and D by ASIN.

| Reason | Products |
|--------|----------|
| Repeated ASIN inside dataset A | 77,256 |
| Outside the 18 groups | 115,201 |
| No ₹ price | 88,684 |
| Title under three words | 20,800 |
| Colour or size variant of a kept product | 283,064 |
| Title in Hindi script, or mixed | 870,225 |
| English-titled, but not chosen for a place | 360,996 |

## Known limits

- Prices and ratings are from 2023, except the few hundred rows that dataset D refreshed.
- Books have no ₹ price. They are hidden whenever the user gives a budget.
- Real smartphones and laptops are few, because most of them carry Hindi titles in the source. The mobiles and laptops groups are mostly accessories and components.
- Stationery holds only the English-titled rows that exist.
- Sub-category names come from two sources and overlap (for example `Clothing` and `Western Wear`). Phase 3 rule attributes give each product a product type.
- Book subjects come from Amazon's shelving and are sometimes wrong. Phase 3 tags topics from the text.
- The mapping of source categories to groups was checked on samples, not row by row.
