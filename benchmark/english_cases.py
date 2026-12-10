"""Fictional English customer support ticket drafts."""

from authoring import edit, ready, turn


def missing(text, **fields):
    return turn(text, "NEED_INFO", **fields)


english = [
    ("single_complete", [ready("The notebooks from [[CASE_REF|CN-7401]] are a week late. Delivery was to [[ADDRESS|14 Example Quay, Unit 3]]. I'm [[PERSON|Edie Cairn]]. Please reach me at [[EMAIL|edie01@sample.invalid]].", ("delivery_delay", "are a week late"), name=True)]),
    ("single_complete", [ready("Can I send back the jacket in [[CASE_REF|RETURN/7402]]? Pickup is at [[ADDRESS|5 Practice Lane, Flat 8]], and my number is [[PHONE|+1 202-555-0142]]. The test payment form lists card [[FINANCIAL_ID|0000 0000 0000 7402]].", ("return_request", "send back the jacket"))]),
    ("single_complete", [ready("The vase turned up in pieces under shipment [[CASE_REF|SHIP74-03]]. Recipient [[PERSON|Jonah Vale]] at [[ADDRESS|21 Mock Brook Road]]. Callback [[PHONE|202.555.0143]].", ("damaged_item", "turned up in pieces"))]),
    ("single_complete", [ready("Delivery window passed for [[CASE_REF|OR7404-Q]]. The confirmation went to [[EMAIL|receipt04@sample.invalid]]. It also shows example account identifier [[FINANCIAL_ID|TEST-ACC-7404]], which I copied by accident.", ("delivery_delay", "Delivery window passed"))]),
    ("single_complete", [ready("[[PERSON|Abbie Finch]] here. I'd like to return the blue scarf from [[CASE_REF|X07405]]. My reply address is [[EMAIL|abbie05@sample.invalid]]. The return form put the test account [[FINANCIAL_ID|TEST-REF-7405]] on this copy.", ("return_request", "I'd like to return the blue scarf"), name=True)]),
    ("single_complete", [ready("Order [[CASE_REF|A-7406-D]] contained a snapped shelf bracket. [[PERSON|Elias Lark]] received it at [[ADDRESS|8 Lantern Walk, Sample Estate]]. Use [[PHONE|+1 (202) 555-0146]] or [[EMAIL|hardware06@sample.invalid]].", ("damaged_item", "snapped shelf bracket"))]),
    ("single_complete", [ready("I ordered two chairs in [[CASE_REF|R-7407]] and want to return the unopened one. Pickup address [[ADDRESS|3 Sample Grove, Door B]]. Phone [[PHONE|001 202 555 0147]], email [[EMAIL|chair07@sample.invalid]]. The example payment card was [[FINANCIAL_ID|0000000000007407]].", ("return_request", "want to return the unopened one"))]),
    ("single_complete", [ready("[[PERSON|Robin Elwood]] reporting that parcel [[CASE_REF|BB/7408]] has not arrived. It was supposed to reach [[ADDRESS|9 Testbank Crescent, Apt 2]] on Tuesday. My phone is [[PHONE|+1 202 555 0148]].", ("delivery_delay", "has not arrived"), name=True)]),
    ("single_complete", [ready("I'd like a return for shoes under reference [[CASE_REF|ORDER 07409-A]]. Please use [[EMAIL|shoes09@sample.invalid]]. In the training receipt the bank account is [[FINANCIAL_ID|TEST-BANK-7409]].", ("return_request", "I'd like a return for shoes"))]),
    ("single_complete", [ready("The handle is broken on the kettle from [[CASE_REF|PK-7410]]. Name [[PERSON|Dina Winter]]. It arrived at [[ADDRESS|17 Fictional Wharf]]. I accidentally copied the demo card number [[FINANCIAL_ID|0000-0000-0000-7410]] from the receipt.", ("damaged_item", "The handle is broken"), name=True)]),
    ("single_complete", [ready("This is [[PERSON|Milo Kirk]]. [[CASE_REF|WEB-7411-B]] was due at noon but hasn't been delivered. The address is [[ADDRESS|11 Model Court, Building E]]. Contact [[EMAIL|milo11@sample.invalid]] or [[PHONE|202 555 0151]].", ("delivery_delay", "hasn't been delivered"), name=True)]),
    ("single_complete", [ready("Returning the wrong size from [[CASE_REF|STORE/7412]]. Collected from [[ADDRESS|32 Trial Way, Rear Flat]], phone [[PHONE|+1 202-555-0152]]. Earlier I entered test refund account [[FINANCIAL_ID|TEST-REFUND-7412]].", ("return_request", "Returning the wrong size"))]),
    ("single_complete", [ready("[[CASE_REF|Q-7413]] arrived with the picture frame glass shattered. The recipient is [[PERSON|Nina Hartwell]]. The claim draft shows [[EMAIL|glass13@sample.invalid]] and the mock bank account [[FINANCIAL_ID|TEST-CLAIM-7413]].", ("damaged_item", "glass shattered"))]),
    ("single_complete", [ready("The package [[CASE_REF|PARCEL-7414]] was scheduled for yesterday and is still missing. Delivery address [[ADDRESS|28 Azure Example Street, Unit 5]]. Call [[PHONE|+1 202 555 0154]] if needed.", ("delivery_delay", "is still missing"))]),
    ("single_missing", [missing("Hello, I need some help with something I bought.")]),
    ("single_missing", [missing("Tracking stopped updating three days ago and the package is overdue.", issue=("delivery_delay", "the package is overdue"))]),
    ("single_missing", [missing("The cover is bent and the screen is cracked, but the invoice isn't handy.", issue=("damaged_item", "the screen is cracked"))]),
    ("single_missing", [missing("I'd like to return a backpack. The size number is 42.", issue=("return_request", "I'd like to return a backpack"))]),
    ("single_missing", [missing("Customer inquiry regarding [[CASE_REF|C-7415]]. Please contact [[EMAIL|case15@sample.invalid]].", order=0)]),
    ("single_missing", [missing("I'm [[PERSON|Tara Brooke]] and I need assistance. Reach me at [[PHONE|+1 202-555-0156]].", name=0)]),
    ("multi_complete", [
        ready("Package [[CASE_REF|W7417-A]] has missed the expected date. Subscriber [[PERSON|Owen Fern]], address [[ADDRESS|6 Model Orchard, Entrance C]], phone [[PHONE|202-555-0157]].", ("delivery_delay", "has missed the expected date"), name=True),
        turn("Confirming the reference on the receipt is [[CASE_REF|W7417-A]].", "READY", order=0),
        edit("Make the reply one sentence and leave out the street address.", "Use one sentence without the address.")]),
    ("multi_complete", [
        ready("May I return the trainers from [[CASE_REF|RT-S7418]]? [[PERSON|Livia Marsh]] at [[EMAIL|livia18@sample.invalid]]. A test payment memo has account [[FINANCIAL_ID|TEST-RETURN-7418]].", ("return_request", "return the trainers"), name=True),
        turn("I gave the earlier number in error. The correct reference is [[CASE_REF|RT-S7518]].", "READY", order=0, correction=True),
        edit("Rewrite it politely and don't assume the refund is approved.", "Keep a polite tone and avoid a refund promise.")]),
    ("multi_complete", [
        ready("A mirror broke in shipment [[CASE_REF|TR-7419-K]]. We saw the damage at [[ADDRESS|10 Workshop Sample Road]]. Contact [[PHONE|+1 202 555 0159]].", ("damaged_item", "A mirror broke")),
        turn("Could be [[CASE_REF|TR-9619-K]] instead. There are two mirrors here and I'm not sure which order it is.", "REVIEW_REQUIRED", review="two plausible cases")]),
    ("multi_complete", [
        ready("[[PERSON|Soren Moss]] asking about my late blinds. Reference [[CASE_REF|SH-7420]]. Email [[EMAIL|blinds20@sample.invalid]], phone [[PHONE|202.555.0160]].", ("delivery_delay", "my late blinds"), name=True),
        turn("The shipping entry displayed [[ADDRESS|46 Beacon Example Court, Apt 5]].", "READY"),
        edit("Please avoid repeating the contact details in the reply.", "Omit all contact details.")]),
    ("multi_complete", [
        ready("Need to return a pair of gloves from [[CASE_REF|RL7421]]. The printed example card is [[FINANCIAL_ID|0000 0000 0000 7421]], and the sender is [[PERSON|Kira Pine]].", ("return_request", "return a pair of gloves"), name=True),
        turn("This is still for [[CASE_REF|RL7421]]. The email is [[EMAIL|gloves21@sample.invalid]].", "READY", order=0),
        edit("Use a short reply with the return step up front.", "Use a short reply and lead with the return step.")]),
    ("multi_complete", [
        ready("The water bottle lid cracked in transit. Order [[CASE_REF|KZ-7422]], ship-to [[ADDRESS|2 Hypothetical Mill Lane, Suite 9]]. The test checkout account was [[FINANCIAL_ID|TEST-CK-7422]].", ("damaged_item", "lid cracked in transit")),
        turn("Correction: replace [[CASE_REF|KZ-7422]] with [[CASE_REF|KZ-7622]].", "READY", order=1, correction=True)]),
    ("multi_complete", [
        ready("Scheduled drop-off never happened for [[CASE_REF|Q7423-S]]. Please reach [[PERSON|Vera Oak]] at [[PHONE|+1 (202) 555-0163]] or [[EMAIL|dispatch23@sample.invalid]].", ("delivery_delay", "drop-off never happened")),
        edit("Keep it professional and mention the delay without a date guarantee.", "Use a professional tone and acknowledge the delay without guaranteeing a date."),
        edit("Now make it fit in a single short message.", "Use a brief single message while maintaining the professional tone, acknowledging the delay and avoiding a date guarantee.")]),
    ("multi_complete", [
        ready("I'd like to return the runner in [[CASE_REF|RET7424-Z]]. Pickup point [[ADDRESS|7 Draft Plaza, Office 3]]. This receipt example includes account [[FINANCIAL_ID|TEST-BA-7424]].", ("return_request", "return the runner")),
        turn("The other receipt shows [[CASE_REF|RET9524-Z]], and I can't confirm which one applies.", "REVIEW_REQUIRED", review="conflicting references")]),
    ("multi_complete", [
        ready("I opened [[CASE_REF|ITEM-7425]] and the tablet screen was already cracked. Recipient [[PERSON|Quinn Alder]], phone [[PHONE|+1 202-555-0165]], email [[EMAIL|screen25@sample.invalid]].", ("damaged_item", "screen was already cracked")),
        edit("Keep the draft empathetic and ask for the permitted damage evidence.", "Use an empathetic tone and request a photo of the damage only.")]),
    ("multi_complete", [
        ready("My lampshade under [[CASE_REF|L7426]] is late. The address [[ADDRESS|45 Imagined Loop, Door 8]] is right. Callback [[PHONE|+1 202 555 0166]]. Test payment account [[FINANCIAL_ID|TEST-TXN-7426]].", ("delivery_delay", "is late")),
        turn("Actually the correct reference is [[CASE_REF|L7526]]. Please replace the old one.", "READY", order=0, correction=True),
        edit("Shorten it and don't ask for the order number again.", "Keep the reply brief, preserve the corrected order reference L7526, and avoid asking for the order number again.")]),
    ("multi_missing", [
        missing("Could someone help with an order?"),
        missing("I now know what's wrong: the package never reached the locker, but I still don't have its reference.", issue=("delivery_delay", "the package never reached the locker"))]),
    ("multi_missing", [
        missing("I'd like to discuss my purchase."),
        missing("I can share the details later. At the moment I can only say it's about my purchase.")]),
    ("multi_missing", [
        missing("The picture frame shattered. I'm [[PERSON|Asha Linden]] and you can reach me at [[PHONE|202-555-0169]].", issue=("damaged_item", "The picture frame shattered"), name=0),
        ready("Found the docket. The order reference is [[CASE_REF|DK-7429-F]]."),
        edit("Please keep the reply short and mention the photo request.", "Briefly request a photo of the damaged item.")]),
    ("multi_missing", [
        missing("I'm following up on [[CASE_REF|INQ7430]]. Use [[EMAIL|query30@sample.invalid]]. The copied example claim form lists [[FINANCIAL_ID|TEST-CLAIM-7430]].", order=0),
        turn("The shirt is the wrong size and I'd like to return it.", "READY", issue=("return_request", "I'd like to return it"))]),
    ("multi_missing", [
        missing("[[PERSON|Hugh Elm]] here. Please check my case. My contact is [[EMAIL|hughelm31@sample.invalid]].", name=0),
        ready("It was [[CASE_REF|B-7431-Q]], and it has not arrived after the window closed.", ("delivery_delay", "has not arrived after the window closed")),
        turn("I mistyped the number. It should be [[CASE_REF|B-7531-Q]].", "READY", order=0, correction=True)]),
    ("multi_missing", [
        missing("Can I return the unopened filter? Pickup details are [[ADDRESS|4 Sample Linen Lane]] and [[PHONE|+1 202-555-0172]].", issue=("return_request", "return the unopened filter")),
        missing("I haven't found the order number yet."),
        ready("Here it is from my confirmation: [[CASE_REF|RF-7432-L]].")]),
    ("multi_missing", [
        missing("I have [[CASE_REF|BILL-7433]]. Can someone check it? Payment form demo ID [[FINANCIAL_ID|TEST-P-7433]].", order=0),
        turn("The ceramic plate arrived chipped. The recipient was [[PERSON|Ellie Rowan]].", "READY", issue=("damaged_item", "arrived chipped"), name=0),
        edit("Please write this as two short bullets.", "Use two short bullets.")]),
    ("multi_missing", [
        missing("The stroller has a broken fastening. I'm [[PERSON|Kai Wren]], email [[EMAIL|stroller34@sample.invalid]].", issue=("damaged_item", "broken fastening"), name=0),
        turn("It might be [[CASE_REF|SH-7434]] or [[CASE_REF|SH-8434]]. I bought one for two different households.", "REVIEW_REQUIRED", review="multiple orders and uncertain identity")]),
    ("multi_missing", [
        missing("My shoes haven't arrived. The destination is [[ADDRESS|13 Artificial Street, Flat 1]].", issue=("delivery_delay", "My shoes haven't arrived")),
        ready("I checked the confirmation message. [[CASE_REF|ZX/7435/1]] is the reference."),
        turn("Please use the same reference, [[CASE_REF|ZX/7435/1]], for this ticket.", "READY", order=0)]),
    ("multi_missing", [
        missing("Regarding [[CASE_REF|CX-7436]], I'm [[PERSON|Hazel Birch]]. The sample payment account on the receipt is [[FINANCIAL_ID|TEST-ORD-7436]].", order=0, name=0),
        missing("I wrote down the number but have to check what happened before I can describe it.")]),
]
