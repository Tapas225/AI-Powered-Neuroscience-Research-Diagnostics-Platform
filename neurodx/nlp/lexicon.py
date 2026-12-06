"""Neurology-focused clinical lexicon used by the offline extractor.

Each concept maps a canonical name to surface forms (regex fragments, matched
case-insensitively on word boundaries). Extend freely; keep forms lowercase.
"""
from __future__ import annotations

from typing import Dict, List

SYMPTOMS: Dict[str, List[str]] = {
    "seizure": [r"seizures?", r"convulsions?", r"fits", r"ictal events?", r"spells"],
    "generalized tonic-clonic seizure": [r"(?:generali[sz]ed )?tonic[- ]clonic(?: seizures?)?", r"gtcs?", r"grand mal"],
    "focal seizure": [r"focal(?: onset)? (?:aware |impaired awareness )?seizures?", r"partial seizures?",
                      r"complex partial seizures?"],
    "absence seizure": [r"absence (?:seizures?|spells?|epilepsy)", r"petit mal", r"staring (?:spells?|episodes?)"],
    "myoclonus": [r"myoclon(?:us|ic jerks?|ic)"],
    "status epilepticus": [r"status epilepticus"],
    "loss of consciousness": [r"loss of consciousness", r"loc", r"unresponsive(?:ness)?", r"passed out", r"syncope"],
    "aura": [r"auras?", r"d[eé]j[aà] vu", r"epigastric rising"],
    "postictal confusion": [r"post[- ]?ictal(?: confusion| state| period)?", r"confused after"],
    "automatisms": [r"automatisms?", r"lip[- ]smacking", r"fumbling"],
    "tongue biting": [r"tongue (?:biting|bite|laceration)", r"bit (?:his|her|their) tongue"],
    "incontinence": [r"(?:urinary )?incontinence", r"wet (?:him|her|them)sel(?:f|ves)"],
    "headache": [r"headaches?", r"cephalgia", r"migraines?"],
    "confusion": [r"confus(?:ion|ed)", r"disorient(?:ed|ation)", r"altered mental status", r"\bams\b"],
    "memory impairment": [r"memory (?:loss|impairment|problems?|deficits?)", r"amnesia", r"forgetful(?:ness)?"],
    "weakness": [r"weakness", r"hemipares(?:is|tic)", r"todd'?s paralysis"],
    "speech disturbance": [r"aphasia", r"dysarthria", r"slurred speech", r"word[- ]finding difficult(?:y|ies)"],
    "visual disturbance": [r"visual (?:disturbance|changes?|hallucinations?)", r"blurred vision", r"diplopia"],
    "dizziness": [r"dizz(?:y|iness)", r"vertigo", r"lightheaded(?:ness)?"],
    "fever": [r"fevers?", r"febrile", r"pyrexia"],
    "sleep deprivation": [r"sleep depriv(?:ed|ation)", r"poor sleep", r"insomnia"],
    "developmental delay": [r"developmental delay", r"intellectual disability"],
    "tremor": [r"tremors?"],
    "nausea/vomiting": [r"nausea", r"vomit(?:ing)?", r"emesis"],
}

MEDICATIONS: Dict[str, List[str]] = {
    "levetiracetam": [r"levetiracetam", r"keppra"],
    "valproate": [r"valpro(?:ate|ic acid)", r"depakote", r"depakene"],
    "lamotrigine": [r"lamotrigine", r"lamictal"],
    "carbamazepine": [r"carbamazepine", r"tegretol"],
    "oxcarbazepine": [r"oxcarbazepine", r"trileptal"],
    "phenytoin": [r"phenytoin", r"dilantin", r"fosphenytoin"],
    "lacosamide": [r"lacosamide", r"vimpat"],
    "topiramate": [r"topiramate", r"topamax"],
    "zonisamide": [r"zonisamide"],
    "clobazam": [r"clobazam", r"onfi"],
    "lorazepam": [r"lorazepam", r"ativan"],
    "diazepam": [r"diazepam", r"valium"],
    "midazolam": [r"midazolam"],
    "phenobarbital": [r"phenobarbital"],
    "ethosuximide": [r"ethosuximide", r"zarontin"],
    "cannabidiol": [r"cannabidiol", r"epidiolex"],
    "brivaracetam": [r"brivaracetam"],
    "cenobamate": [r"cenobamate"],
}

HISTORY: Dict[str, List[str]] = {
    "epilepsy": [r"epilep(?:sy|tic)", r"seizure disorder"],
    "febrile seizures": [r"febrile seizures?"],
    "traumatic brain injury": [r"traumatic brain injury", r"\btbi\b", r"head (?:injury|trauma)", r"concussion"],
    "stroke": [r"stroke", r"\bcva\b", r"cerebrovascular accident", r"infarct"],
    "brain tumor": [r"(?:brain )?tumou?r", r"glioma", r"meningioma"],
    "mesial temporal sclerosis": [r"(?:mesial |hippocampal )temporal sclerosis", r"hippocampal sclerosis", r"\bmts\b"],
    "encephalitis": [r"encephalitis", r"meningitis"],
    "family history of epilepsy": [r"family history of (?:epilepsy|seizures)"],
    "alcohol use": [r"alcohol (?:use|abuse|withdrawal)", r"etoh"],
    "cortical dysplasia": [r"(?:focal )?cortical dysplasia"],
}

EEG_TERMS: Dict[str, List[str]] = {
    "spike-and-wave": [r"spike[- ]and[- ](?:slow[- ])?waves?", r"spike[- ]waves?"],
    "sharp waves": [r"sharp waves?", r"sharps"],
    "focal slowing": [r"focal slowing", r"(?:temporal|frontal) slowing"],
    "generalized slowing": [r"(?:diffuse|generali[sz]ed) slowing", r"encephalopathic"],
    "interictal epileptiform discharges": [r"interictal epileptiform discharges?", r"\bieds?\b",
                                           r"epileptiform (?:discharges?|activity)"],
    "rhythmic delta activity": [r"rhythmic delta", r"\blrda\b", r"\bgrda\b"],
    "periodic discharges": [r"periodic (?:lateralized |generali[sz]ed )?discharges?", r"\blpds?\b", r"\bpleds?\b"],
}

CATEGORIES = {"symptom": SYMPTOMS, "medication": MEDICATIONS, "history": HISTORY, "eeg": EEG_TERMS}

# NegEx-style triggers (scope: up to ~6 tokens after / 3 before)
NEG_PRE = [r"no", r"not", r"denies", r"denied", r"without", r"negative for", r"free of",
           r"absence of", r"no evidence of", r"no history of", r"no h/o", r"never had", r"resolved",
           r"rules? out", r"ruled out", r"unremarkable for", r"nor"]
# post-triggers also mark discontinued medications as not current
NEG_POST = [r"denied", r"absent", r"ruled out", r"was negative", r"not present", r"resolved",
            r"(?:was |were )?discontinued", r"(?:was |were )?stopped", r"weaned off"]
SCOPE_BREAK = [r"but", r"however", r"although", r"except", r"which", r"apart from", r";", r"\."]
UNCERTAIN = [r"possible", r"possibly", r"probable", r"suspected", r"suspicious for", r"concern for",
             r"may have", r"questionable", r"\?", r"vs\.?", r"cannot exclude", r"likely"]
FAMILY = [r"family history", r"mother", r"father", r"sibling", r"brother", r"sister", r"\bfh\b"]
