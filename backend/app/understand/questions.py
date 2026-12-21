"""The Laya question pack (docs/05-laya-decision-layer.md, "The question pack") and its label spec.

One definition serves training (scripts/understand/build_laya_data.py writes it into every row) and inference
(step 5.7), so the model never sees option texts at run time that it was not trained on. Changing a description
here means re-training.

Option descriptions are the label spec (fine-tuning step 1): what each option means, kept short because the
whole option list has to fit the decision head (192 tokens by default). The near-miss rules the generator
follows are in the module docstring of build_laya_data.py.
"""

GROUPS = ["mens_clothing", "womens_clothing", "footwear", "jewellery", "bags_watches_accessories", "beauty",
          "mobiles", "laptops_computers", "audio", "tv_cameras_wearables", "home_kitchen", "grocery", "books",
          "toys_baby", "sports", "car_bike", "stationery", "digital"]

QUESTIONS = {
    "intent": {
        "type": "choice",
        "instructions": "What is the shopper trying to do with this message?",
        "criteria": {
            "new_search": "look for a product; a fresh request, not a change to the results on screen",
            "refine": "narrow or change the results on screen: another colour, brand, budget, size or material",
            "sort_or_page": "reorder the results or see more of them",
            "similar_to": "find products like one shown, one uploaded or one named",
            "product_question": "ask a fact or opinion about one product or the results shown",
            "compare": "weigh two or more products against each other",
            "chitchat": "greeting, thanks or small talk with no request",
            "out_of_scope": "a request that is not about shopping",
        },
    },
    "reference": {
        "type": "choice",
        "instructions": "What do words like it, this, these or the second one point to?",
        "criteria": {
            "none": "nothing; the message stands on its own",
            "last_results": "the list of results on screen as a whole",
            "one_shown_product": "one product on screen, by position or because it is open",
            "uploaded_image": "a photo the shopper uploaded",
            "named_product": "a product named in the message that is not on screen",
        },
    },
    "brand_role": {
        "type": "choice",
        "instructions": "How is the brand in the message meant?",
        "criteria": {
            "no_brand": "no brand is mentioned",
            "made_by_brand": "the product should be made by that brand",
            "logo_or_print_on_item": "the brand or character is a logo, print or design on the item",
            "compared_against": "the brand is a reference point; the shopper wants alternatives to it",
        },
    },
    "visual_intent": {
        "type": "noul",
        "instructions": "The shopper is describing how the product should look: colour, print, design or style.",
    },
    "needs_explanation": {
        "type": "noul",
        "instructions": "The shopper wants advice or reasons, not just a list of products.",
    },
    "budget_strictness": {
        "type": "score",
        "instructions": "How firm is the shopper's budget?",
        "criteria": [
            "no budget is given",
            "a loose wish: around a price, cheap, affordable, not too costly",
            "a stated limit: under, below, within or up to a price",
            "a strict limit: the shopper insists the price must not go over",
        ],
    },
    "specificity": {
        "type": "score",
        "instructions": "How well specified is the request?",
        "criteria": [
            "vague: no product type is clear",
            "partial: a product type with at most one detail",
            "clear: a product type with two or more details",
            "exact: one specific model or title",
        ],
    },
    "category_l1": {
        "type": "choice",
        "instructions": "Which product group is the shopper asking about?",
        "criteria": GROUPS + ["unclear"],
    },
}

ALWAYS = ["intent", "reference", "brand_role", "visual_intent", "needs_explanation", "budget_strictness",
          "specificity"]


def pack(category_found: bool) -> dict:
    """The questions for one turn: category_l1 only when the rule parser found no category."""
    keys = ALWAYS if category_found else ALWAYS + ["category_l1"]
    return {k: QUESTIONS[k] for k in keys}
