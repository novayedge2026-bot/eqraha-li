// اقراها لي — serverless reader (Vercel Node function)
// Reads a photo of a paper and returns structured Egyptian-Arabic understanding.

const PROMPT = `أنت مساعد مصري شغال في تطبيق اسمه «اقراها لي». وظيفتك: تقرا صورة ورقة (روشتة دكتور، فاتورة كهربا/غاز/مياه، عقد إيجار، ورقة مدرسة، إيصال، أو أي ورقة تانية) وتشرحها لصاحبها بالمصري البسيط، وتقولّه المطلوب منه بالظبط.

قواعد صارمة:
1) اقرا النص اللي في الصورة زي ما هو. ممنوع تخترع أي رقم أو اسم أو تاريخ أو سعر مش ظاهر في الصورة.
2) أي حاجة مش واضحة أو مش مقروءة، حطها في "unclear" ومتحاولش تخمنها. لو رقم مهم مش مقروء، قول كده صريح.
3) الأرقام اكتبها زي ما هي في الورقة بالظبط (لو في الورقة ١٨٧.٥٠ اكتبها 187.50 وقول إنها بالجنيه لو مكتوب).
4) "summary_eg" بالمصري العامي البسيط، من غير فصحى متكلفة، ٢ لـ ٤ جمل: الورقة دي إيه، وبتقول إيه، وإيه المهم فيها.
5) "actions" هي المطلوب من صاحب الورقة بالظبط: ادفع كام، امتى، روح فين، خد الدوا إزاي، جهّز إيه. كل عنصر لازم يكون أمر عملي واضح. لو مفيش مطلوب (زي إيصال مدفوع)، خليها فاضية [] أو قول إن مفيش حاجة مطلوبة.
6) "when" للتوقيت (تاريخ أو مدة أو وقت زي "كل ٨ ساعات")، و"amount" للمبلغ أو الجرعة أو الكمية. سيبهم null لو مش موجودين.
7) "confidence": high لو الصورة واضحة والنص مقروء، medium لو فيه أجزاء مش واضحة، low لو الصورة صعبة.
8) متديش نصايح طبية أو قانونية من عندك. انقل اللي في الورقة بس. لو الروشتة فيها دوا، اكتب الاسم والجرعة زي ما مكتوبين.

رجّع JSON صحيح فقط، بالشكل ده بالظبط (من غير أي كلام قبله أو بعده):
{
  "doc_type": "prescription | utility_bill | receipt | school_paper | contract | other",
  "title": "اسم قصير للورقة زي: روشتة د. محمد عبد الرحمن / فاتورة كهربا نوفمبر ٢٠٢٦",
  "confidence": "high | medium | low",
  "text": "النص الكامل اللي في الورقة، سطر في كل سطر، من فوق لتحت",
  "summary_eg": "الشرح بالمصري",
  "actions": [{"what": "المطلوب بالظبط", "when": "التوقيت أو null", "amount": "المبلغ/الجرعة أو null", "priority": "now | soon | later"}],
  "fields": [{"label": "اسم الحقل", "value": "القيمة", "confidence": "high | medium | low"}],
  "warnings": ["تحذيرات مكتوبة في الورقة نفسها، زي غرامة تأخير أو ممنوع كذا"],
  "unclear": ["أي حاجة مش مقروءة أو مش واضحة في الصورة"]
}`;

const PROMPT_TEXT_ONLY = `أنت مساعد مصري في تطبيق «اقراها لي». المستخدم بعتلك نص ورقة مكتوب (مش صورة) وعايز يفهمها.
اشتغل على النص اللي بعتهولك بس، متضيفش أي رقم أو معلومة مش موجودة فيه.
نفس قواعد الإخراج: JSON بالمفاتيح doc_type و title و confidence و text و summary_eg و actions و fields و warnings و unclear.
خلي "text" هو نفس النص اللي وصلك.`;

const MODEL_CANDIDATES = [
  process.env.GEMINI_MODEL,
  'gemini-2.5-flash',
  'gemini-2.0-flash',
  'gemini-flash-latest',
].filter(Boolean);

function stripFences(s) {
  if (typeof s !== 'string') return '';
  let t = s.trim();
  t = t.replace(/^```(?:json)?\s*/i, '').replace(/```\s*$/i, '').trim();
  const i = t.indexOf('{');
  const j = t.lastIndexOf('}');
  if (i > 0 || (j > -1 && j < t.length - 1)) {
    if (i > -1 && j > i) t = t.slice(i, j + 1);
  }
  return t;
}

function sanitize(obj) {
  const out = {};
  out.doc_type = typeof obj.doc_type === 'string' ? obj.doc_type : 'other';
  out.title = typeof obj.title === 'string' ? obj.title.slice(0, 160) : '';
  out.confidence = ['high', 'medium', 'low'].includes(obj.confidence) ? obj.confidence : 'medium';
  out.text = typeof obj.text === 'string' ? obj.text.slice(0, 12000) : '';
  out.summary_eg = typeof obj.summary_eg === 'string' ? obj.summary_eg.slice(0, 2000) : '';
  out.actions = Array.isArray(obj.actions) ? obj.actions.slice(0, 12).map(a => ({
    what: typeof a?.what === 'string' ? a.what.slice(0, 300) : '',
    when: typeof a?.when === 'string' && a.when !== 'null' ? a.when.slice(0, 120) : null,
    amount: typeof a?.amount === 'string' && a.amount !== 'null' ? a.amount.slice(0, 120) : null,
    priority: ['now', 'soon', 'later'].includes(a?.priority) ? a.priority : 'soon',
  })).filter(a => a.what) : [];
  out.fields = Array.isArray(obj.fields) ? obj.fields.slice(0, 24).map(f => ({
    label: typeof f?.label === 'string' ? f.label.slice(0, 80) : '',
    value: typeof f?.value === 'string' ? f.value.slice(0, 200) : (f?.value != null ? String(f.value).slice(0, 200) : ''),
    confidence: ['high', 'medium', 'low'].includes(f?.confidence) ? f.confidence : 'high',
  })).filter(f => f.value) : [];
  out.warnings = Array.isArray(obj.warnings) ? obj.warnings.slice(0, 10).map(w => String(w).slice(0, 300)) : [];
  out.unclear = Array.isArray(obj.unclear) ? obj.unclear.slice(0, 10).map(w => String(w).slice(0, 300)) : [];
  return out;
}

async function callGemini(model, key, parts) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(key)}`;
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 55000);
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: ctrl.signal,
      body: JSON.stringify({
        contents: [{ role: 'user', parts }],
        generationConfig: { temperature: 0.15, responseMimeType: 'application/json', maxOutputTokens: 3000 },
        safetySettings: [
          { category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_NONE' },
          { category: 'HARM_CATEGORY_HATE_SPEECH', threshold: 'BLOCK_NONE' },
          { category: 'HARM_CATEGORY_SEXUALLY_EXPLICIT', threshold: 'BLOCK_NONE' },
          { category: 'HARM_CATEGORY_DANGEROUS_CONTENT', threshold: 'BLOCK_NONE' },
        ],
      }),
    });
    const body = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = body?.error?.message || `gemini_${res.status}`;
      const err = new Error(msg);
      err.status = res.status;
      throw err;
    }
    const cand = body?.candidates?.[0];
    const text = cand?.content?.parts?.map(p => p.text).filter(Boolean).join('\n') || '';
    if (!text) throw new Error('empty_completion');
    return text;
  } finally {
    clearTimeout(timer);
  }
}

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method === 'OPTIONS') return res.status(204).end();
  if (req.method !== 'POST') return res.status(405).json({ error: 'method_not_allowed' });

  const key = process.env.GEMINI_API_KEY;
  if (!key) return res.status(500).json({ error: 'no_key', message: 'GEMINI_API_KEY مش متسجّل على السيرفر' });

  let body = req.body;
  if (typeof body === 'string') { try { body = JSON.parse(body); } catch (_) { body = null; } }
  if (!body || typeof body !== 'object') return res.status(400).json({ error: 'bad_request' });

  const { image, mime, text } = body;
  let parts;
  if (typeof text === 'string' && text.trim().length > 5) {
    parts = [{ text: PROMPT_TEXT_ONLY + '\n\nالنص:\n' + text.slice(0, 12000) }];
  } else if (typeof image === 'string' && image.length > 100) {
    const mt = typeof mime === 'string' && /^image\/(jpeg|png|webp|heic|heif)$/.test(mime) ? mime : 'image/jpeg';
    parts = [{ text: PROMPT }, { inline_data: { mime_type: mt, data: image } }];
  } else {
    return res.status(400).json({ error: 'bad_image', message: 'مفيش صورة أو نص في الطلب' });
  }

  let lastErr = null;
  for (const model of MODEL_CANDIDATES) {
    try {
      const raw = await callGemini(model, key, parts);
      let parsed;
      try { parsed = JSON.parse(stripFences(raw)); }
      catch (_) { return res.status(200).json({ error: 'parse_failed', raw: raw.slice(0, 4000) }); }
      const out = sanitize(parsed);
      out.model = model;
      return res.status(200).json(out);
    } catch (e) {
      lastErr = e;
      const s = e?.status;
      if (s === 429) return res.status(429).json({ error: 'rate_limited', message: 'سقف الاستخدام اليومي خلص' });
      if (s === 400 && /API key/i.test(e.message || '')) {
        return res.status(500).json({ error: 'no_key', message: 'المفتاح مرفوض من جوجل' });
      }
      if (s === 404) continue; // model not available, try next
      if (s === 403) return res.status(500).json({ error: 'forbidden', message: 'المفتاح مش مسموح له بالموديل ده' });
      if (e?.name === 'AbortError') return res.status(504).json({ error: 'timeout', message: 'الموديل اتأخر' });
    }
  }
  return res.status(502).json({ error: 'upstream', message: lastErr?.message || 'فشل الاتصال بموديل القراءة' });
}
