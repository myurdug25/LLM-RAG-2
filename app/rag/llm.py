from __future__ import annotations

from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app import config


_tokenizer = None
_model = None


def _load_llm():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL_NAME)
        _model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL_NAME,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
    return _tokenizer, _model


def build_prompt(query: str, context_chunks: List[dict]) -> str:
    """
    RAG modu: Kullanıcı sorusu + ilgili chunk'lardan oluşan sistem prompt.
    Bağlam yoksa da, modeli "bağlam yok" diyerek gereksiz uydurmadan kaçınmaya iter.
    """
    context_texts = []
    for i, c in enumerate(context_chunks):
        prefix = f"[Kaynak {i+1} - {c.get('source','unknown')}]\n"
        context_texts.append(prefix + c["text"])
    context_block = "\n\n---\n\n".join(context_texts) if context_texts else "Yok"

    prompt = (
        "ÖNEMLİ: MUTLAKA TÜRKÇE CEVAP VER. Başka dil kullanma.\n\n"
        "Aşağıda kullanıcının sorusu ve bu soruya cevap vermek için gerekli TÜM bağlam bilgileri var.\n"
        "Sen bir uzman asistan gibi, bağlamdaki TÜM bilgileri kullanarak DETAYLI ve KAPSAMLI bir TÜRKÇE cevap üret.\n\n"
        "KRİTİK TALİMATLAR:\n"
        "1. Bağlamdaki TÜM bilgileri kullan - hiçbir önemli detayı atlama\n"
        "2. Bağlamdaki her paragrafı, her cümleyi dikkate al\n"
        "3. Cevabın MUTLAKA en az 8-10 cümle olsun - daha uzun olabilir\n"
        "4. Bağlamdaki tüm önemli noktaları açıkla:\n"
        "   - Tanımlar ve açıklamalar\n"
        "   - Nasıl çalıştığı\n"
        "   - Avantajları ve özellikleri\n"
        "   - Kullanım alanları\n"
        "   - Örnekler ve detaylar\n"
        "5. Bağlamdaki bilgileri kendi kelimelerinle TÜRKÇE olarak detaylı şekilde açıkla\n"
        "6. Kısa cevap VERME - konuyu TAM OLARAK ve DETAYLI şekilde açıkla\n"
        "7. Bağlamda birden fazla konu varsa, HEPSİNİ kapsa\n"
        "8. Bağlamdaki bilgileri özetleme, TAM OLARAK açıkla\n\n"
        f"BAĞLAM (TÜM BİLGİLERİ KULLAN):\n{context_block}\n\n"
        f"KULLANICI SORUSU: {query}\n\n"
        "Şimdi yukarıdaki bağlamdaki TÜM bilgileri kullanarak, soruyu DETAYLI ve KAPSAMLI şekilde TÜRKÇE olarak cevapla:\n"
        "CEVAP (DETAYLI TÜRKÇE - EN AZ 8-10 CÜMLE):"
    )
    return prompt


def build_general_prompt(query: str) -> str:
    """
    Genel amaçlı QA modu: Bağlam olmasa da LLM'in kendi bilgisini kullanarak cevap vermesi istenir.
    """
    prompt = (
        "ÖNEMLİ: MUTLAKA TÜRKÇE CEVAP VER.\n\n"
        "TALİMATLAR:\n"
        "- DETAYLI ve KAPSAMLI cevap ver, en az 4-6 cümle\n"
        "- Konuyu tam olarak açıkla, örnekler ver\n"
        "- Kısa cevap verme, detaylı şekilde anlat\n"
        "- Eğer kesin bilgin yoksa, 'Bu konu hakkında yeterli bilgim yok' de\n"
        "- Asla yanlış bilgi verme\n\n"
        f"Soru: {query}\n\n"
        "Cevap (Detaylı Türkçe):"
    )
    return prompt


def generate_answer(
    query: str,
    context_chunks: List[dict],
    allow_general_fallback: bool = True,
) -> str:
    tokenizer, model = _load_llm()
    
    # Bağlam varsa RAG tarzı prompt, hiç yoksa veya istenmiyorsa genel QA prompt
    if context_chunks or not allow_general_fallback:
        prompt_text = build_prompt(query, context_chunks)
    else:
        prompt_text = build_general_prompt(query)
    
    # TinyLlama chat formatını kullan
    if hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template:
        system_msg = (
            "Sen TÜRKÇE konuşan bir uzman asistansın. "
            "Kullanıcının sorularına MUTLAKA ve SADECE TÜRKÇE cevap ver. "
            "Asla İngilizce, İspanyolca veya başka dil kullanma. "
            "Sadece TÜRKÇE yaz. "
            "DETAYLI ve KAPSAMLI cevaplar ver - MUTLAKA en az 8-10 cümle, mümkünse daha fazla. "
            "Verilen bağlamdaki TÜM bilgileri kullan - hiçbir detayı atlama. "
            "Konuyu tam olarak açıkla, örnekler ver, kısa cevap VERME. "
            "Bağlamdaki her bilgiyi detaylı şekilde açıkla. "
            "Eğer bilgin yoksa, 'Bu konu hakkında yeterli bilgim yok' de."
        )
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt_text}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        # Chat template yoksa prompt'a Türkçe talimatı ekle
        prompt = f"[ÖNEMLİ: SADECE TÜRKÇE CEVAP VER, BAŞKA DİL KULLANMA] {prompt_text}"

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)

    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    else:
        inputs = {k: v for k, v in inputs.items()}

    with torch.no_grad():
        # Temperature 0.6 olduğu için sampling kullan (daha iyi kalite)
        output_ids = model.generate(
            **inputs,
            max_new_tokens=config.LLM_MAX_NEW_TOKENS,
            temperature=config.LLM_TEMPERATURE,
            repetition_penalty=config.LLM_REPETITION_PENALTY,
            top_p=config.LLM_TOP_P,
            top_k=config.LLM_TOP_K,
            do_sample=True,  # Sampling ile daha iyi kalite
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=2,
        )

    # Sadece yeni üretilen kısmı al (prompt'u çıkar)
    input_length = inputs['input_ids'].shape[1]
    generated_ids = output_ids[0][input_length:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    # Chat template'den gelen ekstra token'ları temizle
    if answer.startswith("<|assistant|>"):
        answer = answer.replace("<|assistant|>", "").strip()
    
    # Tekrarlayan cümleleri temizle
    sentences = answer.split('.')
    seen = set()
    cleaned_sentences = []
    for s in sentences:
        s_clean = s.strip()
        if s_clean and s_clean.lower() not in seen:
            seen.add(s_clean.lower())
            cleaned_sentences.append(s_clean)
    answer = '. '.join(cleaned_sentences)
    if answer and not answer.endswith('.'):
        answer += '.'
    
    # Eğer boşsa, fallback olarak tüm metni döndür
    if not answer:
        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        for marker in ["CEVAP:", "Cevap:", "Cevap (Türkçe):", "<|assistant|>"]:
            if marker in full_text:
                answer = full_text.split(marker, 1)[1].strip()
                break
        if not answer:
            answer = full_text.strip()
    
    # Yabancı dilleri tespit et - Türkçe karakter kontrolü
    turkish_chars = set("çğıöşüÇĞIİÖŞÜ")
    has_turkish = any(c in answer for c in turkish_chars)
    # Yaygın yabancı dil kelimeleri
    foreign_indicators = ["the ", "and ", "is ", "are ", "que ", "una ", "para ", "der ", "die ", "das "]
    has_foreign = any(indicator in answer.lower() for indicator in foreign_indicators)
    
    if len(answer) > 30 and (has_foreign or (not has_turkish and any(c.isalpha() for c in answer))):
        # Yabancı dil tespit edildi, bağlamdan direkt çeviri yap
        if context_chunks:
            # Bağlam varsa, bağlamdan özet çıkar
            context_summary = " ".join([c.get("text", "")[:200] for c in context_chunks[:2]])
            return f"Bağlamdan özet: {context_summary[:300]}..."
        return "Üzgünüm, bu soruya Türkçe cevap üretemedim. Lütfen soruyu farklı şekilde sorun."
    
    # Son temizlik: çok kısa cevapları kontrol et
    if not answer or len(answer) < 20:
        return "Üzgünüm, bu soruya yeterli cevap üretemedim. Lütfen soruyu farklı şekilde sorun."
    
    # Eğer cevap çok kısa ve bağlam varsa, bağlamdan direkt özet çıkar
    if len(answer) < 150 and context_chunks:
        # Bağlamdaki tüm bilgileri birleştir ve özet çıkar
        all_context = []
        for c in context_chunks:
            text = c.get("text", "").strip()
            if text:
                all_context.append(text)
        
        if all_context:
            # Bağlamdaki bilgileri birleştir ve düzenle
            combined_context = "\n\n".join(all_context)
            # Kısa cevabı genişlet
            if answer and len(answer) > 20:
                return f"{answer}\n\n{combined_context[:800]}"
            else:
                # Cevap yoksa direkt bağlamdan özet çıkar
                return f"Bağlamdaki bilgilere göre:\n\n{combined_context[:1000]}"
    
    return answer


