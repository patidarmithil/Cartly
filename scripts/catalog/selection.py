"""Shared row picker for steps 2.7 and 2.8: popular products first, then a random tail, under caps."""
import collections
import pandas as pd

POPULAR, BRAND_CAP, L2_CAP, SEED = 0.7, 0.05, 0.25, 7
L2_CAPS = {"Lingerie & Nightwear": 0.10, "Innerwear": 0.10}  # plentiful in the sources, a small part of a clothing shop
ALWAYS = {"Smartphones", "Laptops", "Gift Cards"}  # scarce sub-categories: every row is taken


def pick(rows, quota):
    """Choose `quota` rows of one group. Returns the chosen rows with a `picked_as` column, and a summary.

    70% of the places go to the most-rated products and 30% to a random draw from the rest. One brand is
    held to 5% of the places and one sub-category to 25% (less for those in L2_CAPS); the caps are
    relaxed only if the group cannot be filled otherwise.
    """
    rows = rows.sort_values(["rating_count", "rating"], ascending=False)
    quota = min(len(rows), quota)
    brand, l2 = rows.brand_guess.fillna("").tolist(), rows.category_l2.tolist()
    how, brands, l2s = {}, collections.Counter(), collections.Counter()

    def take(order, upto, tag, brand_cap=True, l2_cap=True):
        for i in order:
            if len(how) >= upto:
                return
            if i in how:
                continue
            if brand_cap and brand[i] and brands[brand[i]] >= BRAND_CAP * quota:
                continue
            if l2_cap and l2s[l2[i]] >= L2_CAPS.get(l2[i], L2_CAP) * quota:
                continue
            how[i] = tag
            brands[brand[i]] += 1
            l2s[l2[i]] += 1

    everything = range(len(rows))
    take([i for i in everything if l2[i] in ALWAYS], quota, "scarce", brand_cap=False, l2_cap=False)
    take(everything, max(len(how), round(POPULAR * quota)), "popular")
    take(pd.Series(list(everything)).sample(frac=1, random_state=SEED).tolist(), quota, "tail")
    take(everything, quota, "fill_no_l2_cap", l2_cap=False)
    take(everything, quota, "fill_no_caps", brand_cap=False, l2_cap=False)
    part = rows.iloc[list(how)].copy()
    part["picked_as"] = list(how.values())
    named = [n for b, n in brands.items() if b]
    summary = {"available": len(rows), "picked": len(part), "picked_as": dict(collections.Counter(how.values())),
               "with_10_ratings": int((part.rating_count >= 10).sum()),
               "top_brand_share": round(max(named, default=0) / max(len(part), 1), 3),
               "sub_categories": dict(l2s.most_common(6))}
    return part, summary
