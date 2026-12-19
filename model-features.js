// PawPromise long-stay model feature builder.
// Mirrors the training feature construction (features.py Xv2, 102 tabular
// columns) so browser inference feeds the distilled ONNX student exactly
// what it was trained on. Input listing fields use PetFinder.my names:
// Type, Age (months), Breed1, Gender, Color1, Color2, MaturitySize,
// FurLength, Vaccinated, Sterilized, Health, Fee (RM), Description, PhotoAmt.
(function (global) {
  "use strict";
  var POS = "lovely sweet friendly playful gentle adorable cute loving affectionate calm smart healthy vaccinated dewormed trained litter".split(" ");
  var NEG = "urgent sick injured abandoned dumped stray scared shy aggressive bite medical surgery blind deaf disabled senior old".split(" ");
  var URG = "urgent please help asap immediately desperate".split(" ");
  var CONTACT = "call whatsapp sms contact pm message".split(" ");

  function countWord(lower, w) {
    var m = lower.match(new RegExp("\\b" + w + "\\b", "g"));
    return m ? m.length : 0;
  }
  function lex(lower, words) {
    var n = 0;
    for (var i = 0; i < words.length; i++) n += countWord(lower, words[i]);
    return n;
  }
  function countChar(s, re) {
    var m = s.match(re);
    return m ? m.length : 0;
  }

  // Returns {tabular: Float32Array(102), termCounts: Float32Array(8000)}
  function buildFeatures(listing, meta) {
    var desc = listing.Description || "";
    var lower = desc.toLowerCase();
    var words = desc.trim() ? desc.trim().split(/\s+/) : [];
    var wordsN = words.length;
    var age = +listing.Age || 0;
    var photo = +listing.PhotoAmt || 0;
    var fee = +listing.Fee || 0;
    var ageLog = Math.log1p(age), photoLog = Math.log1p(photo);
    var sick = listing.Health !== "Healthy" ? 1 : 0;
    var isCat = listing.Type === "Cat" ? 1 : 0;
    var vaccNo = listing.Vaccinated === "No" ? 1 : 0;
    var sterNo = listing.Sterilized === "No" ? 1 : 0;
    var posN = lex(lower, POS), negN = lex(lower, NEG);
    var f = {
      age_log: ageLog, senior: age > 84 ? 1 : 0, young: age <= 12 ? 1 : 0,
      black: listing.Color1 === "Black" ? 1 : 0, sick: sick,
      photo_log: photoLog, photo0: photo === 0 ? 1 : 0,
      desc_log: Math.log1p(desc.length), fee_log: Math.log1p(fee),
      fee0: fee === 0 ? 1 : 0, is_cat: isCat, vacc_no: vaccNo,
      ster_no: sterNo, male: listing.Gender === "Male" ? 1 : 0,
      age_m: age, photo: photo, fee: fee, desc_words: wordsN,
      desc_excl: countChar(desc, /!/g), desc_caps: countChar(desc, /[A-Z]/g),
      desc_digit: countChar(desc, /\d/g),
      has_color2: listing.Color2 ? 1 : 0,
      age_x_photo: ageLog * photoLog, sick_x_age: sick * ageLog,
      ster_x_vacc: sterNo * vaccNo, cat_x_ster: isCat * sterNo,
      photo_sq: photoLog * photoLog, age_sq: ageLog * ageLog,
      pos_n: posN, neg_n: negN, urg_n: lex(lower, URG),
      contact_n: lex(lower, CONTACT),
      pos_rate: posN / (wordsN + 1), neg_rate: negN / (wordsN + 1),
      sentences: countChar(desc, /[.!?]/g) + 1,
      avg_word_len: desc.length / (wordsN + 1),
      caps_ratio: countChar(desc, /[A-Z]/g) / (desc.length + 1),
      quest_n: countChar(desc, /\?/g),
      has_phone: /\d{7,}/.test(desc) ? 1 : 0,
      desc_empty: wordsN === 0 ? 1 : 0,
      len_b0: wordsN < 10 ? 1 : 0,
      len_b1: wordsN >= 10 && wordsN < 40 ? 1 : 0,
      len_b2: wordsN >= 40 && wordsN < 100 ? 1 : 0,
      len_b3: wordsN >= 100 ? 1 : 0,
      words_x_photo: Math.log1p(wordsN) * photoLog,
      ph1: photo === 1 ? 1 : 0, ph23: photo >= 2 && photo <= 3 ? 1 : 0,
      ph4p: photo >= 4 ? 1 : 0, ph_x_desc: photo * Math.log1p(wordsN),
      ph_x_age: photo * ageLog, ph_per_fee: photo / (fee + 10),
      breed_freq: (meta.breed_freq && meta.breed_freq[listing.Breed1]) || 0,
      color_freq: (meta.color_freq && meta.color_freq[listing.Color1]) || 0,
      fee_b: fee <= 0 ? 0 : fee <= 50 ? 1 : fee <= 150 ? 2 : 3,
      age_b: age <= 2 ? 0 : age <= 6 ? 1 : age <= 12 ? 2 : age <= 36 ? 3 : age <= 84 ? 4 : 5
    };
    var dummySrc = {
      Breed1: listing.Breed1, Color1: listing.Color1,
      MaturitySize: listing.MaturitySize, FurLength: listing.FurLength,
      Health: listing.Health, Vaccinated: listing.Vaccinated,
      Sterilized: listing.Sterilized, Gender: listing.Gender
    };
    var cols = meta.tabular_columns;
    var tabular = new Float32Array(cols.length);
    for (var i = 0; i < cols.length; i++) {
      var c = cols[i];
      if (Object.prototype.hasOwnProperty.call(f, c)) { tabular[i] = f[c]; continue; }
      var us = c.indexOf("_");
      var field = c.slice(0, us), value = c.slice(us + 1);
      tabular[i] = dummySrc[field] === value ? 1 : 0;
    }
    // TF-IDF term counts: lowercase, tokens = runs of >=2 word chars,
    // unigrams + adjacent bigrams, counted into vocab order (tokenizer spec
    // from model meta; sublinear TF / IDF / SVD live inside the ONNX graph).
    var vocabIndex = meta._vocabIndex;
    if (!vocabIndex) {
      vocabIndex = new Map();
      meta.vocab.forEach(function (t, j) { vocabIndex.set(t, j); });
      meta._vocabIndex = vocabIndex;
    }
    var termCounts = new Float32Array(meta.vocab.length);
    var tokens = lower.match(/[a-z0-9_]{2,}/g) || [];
    for (var k = 0; k < tokens.length; k++) {
      var idx = vocabIndex.get(tokens[k]);
      if (idx !== undefined) termCounts[idx] += 1;
      if (k + 1 < tokens.length) {
        var bi = vocabIndex.get(tokens[k] + " " + tokens[k + 1]);
        if (bi !== undefined) termCounts[bi] += 1;
      }
    }
    return { tabular: tabular, termCounts: termCounts };
  }

  var api = { buildFeatures: buildFeatures };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.PawModelFeatures = api;
})(typeof window !== "undefined" ? window : globalThis);
