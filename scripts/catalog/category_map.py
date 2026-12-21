"""Lookup tables that place source categories into Cartly's 18 groups.

This is the reviewed table the dataset doc asks for. Edit here, then rerun s26_clean.py.

A target is either a group, or a resolver name starting with "?" that picks the group
from the title (see RESOLVERS in s26_clean.py). "other" means outside the 18 groups.
"""

GROUPS = {
    # group: image role
    "womens_clothing": "visual",
    "mens_clothing": "visual",
    "footwear": "visual",
    "bags_watches_accessories": "visual",
    "jewellery": "visual",
    "mobiles": "supporting",
    "laptops_computers": "supporting",
    "audio": "supporting",
    "tv_cameras_wearables": "supporting",
    "home_kitchen": "supporting",
    "beauty": "supporting",
    "sports": "supporting",
    "toys_baby": "supporting",
    "car_bike": "supporting",
    "stationery": "supporting",
    "books": "minimal",
    "grocery": "minimal",
    "digital": "minimal",
}

# ---- Dataset A: main_category default, then (main, sub) overrides ----
A_MAIN = {
    "accessories": "bags_watches_accessories",
    "appliances": "home_kitchen",
    "bags & luggage": "bags_watches_accessories",
    "beauty & health": "beauty",
    "car & motorbike": "car_bike",
    "grocery & gourmet foods": "grocery",
    "home & kitchen": "home_kitchen",
    "home, kitchen, pets": "other",
    "industrial supplies": "other",
    "kids' fashion": "other",
    "men's clothing": "mens_clothing",
    "men's shoes": "footwear",
    "music": "other",
    "pet supplies": "other",
    "sports & fitness": "sports",
    "stores": "?fashion_any",
    "toys & baby products": "toys_baby",
    "tv, audio & cameras": "tv_cameras_wearables",
    "women's clothing": "womens_clothing",
    "women's shoes": "footwear",
}
A_SUB = {
    ("accessories", "Jewellery"): "jewellery",
    ("accessories", "Fashion & Silver Jewellery"): "jewellery",
    ("accessories", "Gold & Diamond Jewellery"): "jewellery",
    ("beauty & health", "Diet & Nutrition"): "grocery",
    ("beauty & health", "Household Supplies"): "home_kitchen",
    ("beauty & health", "Value Bazaar"): "other",
    ("kids' fashion", "Kids' Shoes"): "footwear",
    ("kids' fashion", "School Bags"): "bags_watches_accessories",
    ("kids' fashion", "Kids' Watches"): "bags_watches_accessories",
    ("stores", "Men's Fashion"): "?fashion_men",
    ("stores", "Women's Fashion"): "?fashion_women",
    ("stores", "Sportswear"): "?fashion_sport",
    ("tv, audio & cameras", "All Electronics"): "?electronics",
    ("tv, audio & cameras", "Headphones"): "audio",
    ("tv, audio & cameras", "Speakers"): "audio",
    ("tv, audio & cameras", "Home Audio & Theater"): "audio",
    ("tv, audio & cameras", "Home Entertainment Systems"): "audio",
}

# ---- Dataset D: search_category ----
D_MAP = {
    "laptop": ("laptops_computers", "Laptops"),
    "tablet": ("laptops_computers", "Tablets"),
    "keyboard": ("laptops_computers", "Keyboards"),
    "mouse": ("laptops_computers", "Mice"),
    "monitor": ("laptops_computers", "Monitors"),
    "webcam": ("laptops_computers", "Webcams"),
    "smartphone": ("mobiles", "Smartphones"),
    "headphones": ("audio", "Headphones"),
    "earbuds": ("audio", "Earbuds"),
    "smartwatch": ("tv_cameras_wearables", "Smartwatches"),
    "camera": ("tv_cameras_wearables", "Cameras"),
}

# ---- Dataset B: 214 category names, most of them Hindi ----
# One line per category, in the order of descending row count:  rows|target|English name
# The row count is the alignment key: s26_clean.py checks it against the data, so a
# line cannot silently attach to the wrong Hindi name.
B_LINES = """
38316|sports|Sports, Fitness & Outdoors
31918|home_kitchen|Home & Kitchen
27607|bags_watches_accessories|Men's Sunglasses
27211|footwear|Men's Shoes
25085|bags_watches_accessories|Suitcases & Trolley Bags
24860|jewellery|Fashion Jewellery
23855|footwear|Women's Shoes
21463|?fashion_any|Amazon Fashion
20678|bags_watches_accessories|Handbags & Purses
19956|beauty|Make-up
19183|bags_watches_accessories|Accessories
19140|mens_clothing|T-shirts & Polos
19099|beauty|Fragrance
19018|footwear|Kids' Shoes
18497|jewellery|Precious Jewellery
18315|mens_clothing|Innerwear
17873|mens_clothing|Shirts
17466|mens_clothing|Jeans
17368|beauty|Hair Care
17263|bags_watches_accessories|Women's Sunglasses
17261|womens_clothing|Lingerie & Nightwear
16959|bags_watches_accessories|Men's Hats & Caps
16766|womens_clothing|Western Wear
16160|bags_watches_accessories|Rucksacks
16102|footwear|Men's Formal Shoes
15960|bags_watches_accessories|Men's Wallets
15916|beauty|Bath & Shower
15369|footwear|Women's Fashion Sandals
13759|footwear|Men's Casual Shoes
13627|bags_watches_accessories|Men's Ties
13368|bags_watches_accessories|Watches
13317|bags_watches_accessories|Backpacks
13235|footwear|Men's Sports Shoes
12823|bags_watches_accessories|Men's Belts
12711|other|Industrial & Scientific
12320|bags_watches_accessories|Travel Accessories
12231|jewellery|Men's Jewellery
11652|jewellery|Girls' Jewellery
11534|bags_watches_accessories|Luggage & Bags
11516|laptops_computers|Computers & Accessories
11222|beauty|Skin Care
11209|mens_clothing|Kurta Sets
11037|jewellery|Jewellery
10783|other|Dog Supplies
10642|other|Musical Instruments
10374|home_kitchen|Home Décor
10299|home_kitchen|Household Supplies
10264|bags_watches_accessories|Wallets & Pocket Organisers
10231|audio|Headphones
10219|footwear|Women's Ballet Flats
10124|audio|Speakers
9994|stationery|Office Products
9914|laptops_computers|Networking Devices
9780|home_kitchen|Cushions & Cushion Covers
9600|other|Fish & Aquatics
9593|other|Small Animals
9590|sports|Strength Training
9588|beauty|Contact Lenses
9584|tv_cameras_wearables|Activity Trackers
9583|tv_cameras_wearables|Camera Filters
9567|tv_cameras_wearables|Camera Cleaning
9558|tv_cameras_wearables|Tripods & Monopods
9543|tv_cameras_wearables|Photo Studio & Lighting
9536|mobiles|Phone Armbands
9527|tv_cameras_wearables|Tripod Accessories
9502|beauty|Feminine Hygiene
9491|tv_cameras_wearables|Flash Accessories
9484|tv_cameras_wearables|Home Theatre, TV & Video
9481|tv_cameras_wearables|Lens Accessories
9477|other|Cat Supplies
9458|grocery|Snack Foods
9434|tv_cameras_wearables|Camera Batteries & Chargers
9418|laptops_computers|Monitors
9383|home_kitchen|Bedding & Linen
9346|laptops_computers|External Devices & Data Storage
9341|?clothing_by_gender|Sweatshirts & Hoodies
9238|sports|Exercise & Fitness Accessories
9146|sports|Football
8980|car_bike|Helmets
8958|home_kitchen|Slipcovers
8879|tv_cameras_wearables|Security Cameras
8854|bags_watches_accessories|Travel Duffles
8758|beauty|Personal Care Appliances
8684|home_kitchen|Carpets & Rugs
8633|laptops_computers|Components
8630|tv_cameras_wearables|Digital Camera Accessories
8576|home_kitchen|Kitchen & Dining
8538|grocery|Diet & Nutrition
8514|other|Bird Supplies
8440|bags_watches_accessories|Bags & Backpacks
8339|beauty|Health Care Devices
8198|tv_cameras_wearables|Camera Film
8168|mens_clothing|Coats & Jackets
8111|mobiles|Screen Guards
7998|beauty|Adult Diapers & Incontinence
7996|sports|Yoga
7992|grocery|Sports Supplements
7973|home_kitchen|Kitchen Storage & Containers
7888|laptops_computers|Computer Accessories
7824|jewellery|Loose Gemstones & Diamonds
7790|home_kitchen|Heating, Cooling & Air Quality
7787|mobiles|Cases & Covers
7757|mens_clothing|Suits, Blazers & Waistcoats
7609|grocery|Coffee, Tea & Beverages
7552|tv_cameras_wearables|Video Camera Accessories
7225|sports|Badminton
7076|tv_cameras_wearables|Camera Cases & Bags
7023|laptops_computers|Laptops
6819|beauty|Personal Care
6785|stationery|Craft Materials
6647|?fashion_women|Women's Fashion
6576|home_kitchen|Indoor Lighting
6397|beauty|Luxury Beauty
6396|home_kitchen|Kitchen & Home Appliances
6384|sports|Cricket
6237|home_kitchen|Cleaning Supplies
6147|digital|Software
6056|laptops_computers|Memory Cards
5989|womens_clothing|Bras & Sports Bras
5779|jewellery|Boys' Jewellery
5548|other|Sexual Wellness
5522|sports|Cycling
5472|mens_clothing|Kurtas
5167|mobiles|Mobiles & Accessories
5166|tv_cameras_wearables|Telescope Accessories
5012|bags_watches_accessories|Men's Mufflers & Scarves
4985|jewellery|Women's Jewellery
4981|womens_clothing|Lehenga Choli
4931|?fashion_kids|Kids' Fashion
4697|womens_clothing|Dresses & Jumpsuits
4350|mobiles|Power Banks
4201|mens_clothing|Winterwear
4165|mens_clothing|Formal Trousers
4028|grocery|Family Nutrition
3906|laptops_computers|Printers
3412|beauty|Ayurveda
3243|other|All Categories
3168|laptops_computers|Desktops
3151|sports|Men's Sports Shorts
3122|car_bike|Car & Motorbike
3103|home_kitchen|Air Coolers
3036|sports|Men's Track Pants
3018|sports|Cardio Machines
3017|home_kitchen|Refrigerators
3000|?fashion_men|Men's Fashion
2953|home_kitchen|Dining Tables
2869|mens_clothing|Nehru Jackets
2786|mens_clothing|Formal Shirts
2733|tv_cameras_wearables|Action Camera Accessories
2565|sports|Women's Sportswear
2502|mens_clothing|Sweaters
2392|sports|Exercise & Fitness
2370|home_kitchen|Bedsheets
2242|home_kitchen|Vacuum & Floor Care
2172|jewellery|Statement Jewellery
2096|mens_clothing|Thermals
2037|womens_clothing|Kurtas & Kurtis
2028|tv_cameras_wearables|Camera Straps
1971|mens_clothing|Men's Clothing
1970|jewellery|Baby Jewellery
1902|sports|Camping Headlamps
1806|bags_watches_accessories|Men's Gloves
1721|sports|Men's Sports Shirts & Tees
1505|mobiles|Mobile Accessories
1493|grocery|Grocery & Gourmet Foods
1445|beauty|Health & Personal Care
1388|laptops_computers|Tablets
1360|home_kitchen|Mixer Grinders
1216|bags_watches_accessories|Men's Stoles
1168|bags_watches_accessories|Men's Watches
1150|?fashion_sport|Men's Sportswear
1078|tv_cameras_wearables|Televisions
1078|home_kitchen|Washing Machines & Dryers
908|footwear|Shoe Care & Accessories
813|home_kitchen|Garden & Outdoors
800|mens_clothing|Dhotis
780|beauty|Men's Grooming
713|home_kitchen|Irons
675|home_kitchen|Fine Art
461|bags_watches_accessories|Women's Handbags
428|audio|Home Theatre Systems
408|sports|Stopwatches
402|sports|Sports Collectibles
394|home_kitchen|Mixer Grinders
322|home_kitchen|Renewed Home & Kitchen
285|beauty|Skin Care
271|home_kitchen|Handicrafts
234|toys_baby|Baby Bath & Skin Care
229|?electronics|Amazon Renewed
220|toys_baby|Baby Diapers & Wipes
215|home_kitchen|Deep Fryers & Air Fryers
190|home_kitchen|Air Conditioners
151|tv_cameras_wearables|Gaming Consoles
150|grocery|Breakfast & Spreads
125|tv_cameras_wearables|Running GPS Watches
123|tv_cameras_wearables|DSLR Cameras
122|?electronics|Gaming
115|beauty|Beauty
114|beauty|Pain Relief
103|mens_clothing|Sports Coats & Blazers
103|toys_baby|Baby Pharmacy
85|jewellery|Kundan Jewellery
75|home_kitchen|Room Heaters
65|beauty|Skin Care
62|home_kitchen|Laundry
62|beauty|Diabetes Care
62|beauty|Hair Care
45|grocery|Tea & Coffee
44|other|Pet Food
34|grocery|Sports Nutrition
32|sports|Yoga
23|beauty|Vitamins & Supplements
22|home_kitchen|Cleaning
19|other|Everyday Essentials
"""
B_ROWS = [tuple(l.split("|")) for l in B_LINES.strip().split("\n")]


# Final size of each group in the 100k catalog, after the decisions of 2026-10-14 (English titles only,
# about 4,000 books from dataset C, digital goods and stationery cut to what exists). The places freed
# went to groups with spare English rows. The dataset doc holds the first plan.
TARGETS = {
    "womens_clothing": 10500, "mens_clothing": 9000, "footwear": 8000, "bags_watches_accessories": 6000,
    "jewellery": 3500, "mobiles": 6500, "laptops_computers": 7000, "audio": 5000, "tv_cameras_wearables": 5000,
    "home_kitchen": 12000, "beauty": 6000, "sports": 4830, "toys_baby": 3000, "car_bike": 2000,
    "stationery": 70, "books": 4000, "grocery": 7000, "digital": 600,
}
assert sum(TARGETS.values()) == 100000 and set(TARGETS) == set(GROUPS)


# Share of the books target given to each dataset C subject (weights, scaled to TARGETS["books"]).
# Subjects not listed are promotional shelves or too small and are left out. Weighted towards what an
# Indian reader searches for: self-help, money, exam and study books, children's, technology.
BOOK_SUBJECTS = {
    "Literature & Fiction": 400, "Children's Books": 350, "Self-Help": 350, "Business & Money": 350,
    "Mystery, Thriller & Suspense": 250, "Science Fiction & Fantasy": 250, "Biographies & Memoirs": 250,
    "Computers & Technology": 250, "Teen & Young Adult": 200, "History": 200, "Science & Math": 200,
    "Health, Fitness & Dieting": 200, "Romance": 150, "Religion & Spirituality": 150, "Cookbooks, Food & Wine": 150,
    "Politics & Social Sciences": 150, "Education & Teaching": 150, "Comics & Graphic Novels": 150,
    "Reference": 100, "Parenting & Relationships": 100, "Engineering & Transportation": 100,
    "New, Used & Rental Textbooks": 100, "Test Preparation": 85, "Humor & Entertainment": 80, "Travel": 80,
    "Sports & Outdoors": 80, "Arts & Photography": 80, "Crafts, Hobbies & Home": 80, "Medical Books": 60,
}


def book_quotas(total):
    """Places per subject, summing exactly to `total`."""
    scale = total / sum(BOOK_SUBJECTS.values())
    quotas = {s: int(w * scale) for s, w in BOOK_SUBJECTS.items()}
    quotas["Literature & Fiction"] += total - sum(quotas.values())
    return quotas
