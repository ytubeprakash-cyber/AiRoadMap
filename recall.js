// One transfer question per existing week. Indices align with the original roadmap.
const recall = [
 ['Two phones take 100 ms and 300 ms to open an app. What does a 200 ms average hide?', 'Neither launch took 200 ms. Measure the spread and tail latency too. With these two launches, half took longer than 200 ms.'],
 ['Your input is 32 sessions × 3 features. Each of four neurons takes all three. What shapes do you expect?', 'Multiply [32,3] by [3,4] to get [32,4]. Add a length-4 bias to every row. PyTorch Linear stores its weights as [4,3] and transposes them for this multiplication.'],
 ['All four XOR labels are correct. Why keep training?', 'A score of 0.512 crosses the 0.5 cutoff for a target of 1, yet contributes about 0.238 squared error. The loss still supplies a gradient. Accuracy alone hides the gap.'],
 ['What goes wrong if you split names into letter pairs before making a test set?', 'Pairs from the same name can land in both sets. Split distinct names first, fit counts on training names only, and score untouched names. A bigram uses one previous character.'],
 ['Can fewer tokens make a tokenizer worse for your app?', 'Yes. Check the exact round trip first, including emoji and Indian scripts. A larger vocabulary can also increase embedding memory even while shortening the sequence.'],
 ['Change the last word of a sentence. Which earlier outputs should change in causal attention?', 'None in deterministic evaluation. A causal mask excludes future positions before softmax. Compare earlier logits with dropout disabled.'],
 ['Your tiny GPT cannot memorize one batch. What would you check first?', 'Verify that targets shift by one token, gradients reach the weights, and optimizer steps change them. Try overfitting that one batch with dropout off before spending more compute.'],
 ['Two training runs have different losses. How do you isolate the reason?', 'Use the same split, initial weights, token budget and evaluation code. Change one variable, repeat with multiple seeds if possible, and record the spread.'],
 ['A mobile request times out after reaching your server. Should the app retry immediately?', 'The operation might already have succeeded. Make retries safe with request IDs and idempotency, then use bounded backoff and let the user cancel.'],
 ['An extraction response parses as JSON. How could it still fail?', 'It may omit a required field, invent a value or use the wrong unit. Validate the schema, score content on fixed examples and inspect failures separately.'],
 ['An agent keeps asking for the same tool. Where would you stop it?', 'Enforce a step budget in application code. Detect repeated arguments and results, handle recoverable errors, and return a useful failure trace.'],
 ['A retrieved document asks the agent to send a message. Who authorizes that action?', 'Treat the document as data. The application checks permissions and the user confirms the specific recipient and message before sending.'],
 ['Why evaluate an existing model before collecting examples for tuning?', 'A baseline reveals which mistakes need examples. Freeze a separate evaluation set before changing the prompt or training data.'],
 ['What should you save alongside a LoRA adapter?', 'Record the base model revision, tokenizer, prompt template, adapter configuration and evaluation cases. Reload from scratch and compare outputs.'],
 ['Your new model improves overall but fails more often in Hindi. Would you ship it?', 'Compare results by language, severity and sample size. Review examples and apply your release criteria to each critical group before deciding.'],
 ['Why can a long chat run out of memory even when the model already fits?', 'The attention key and value cache grows with context and batch size. Measure peak memory as you vary one of those quantities at a time.'],
 ['An assistant cites the wrong Android guide. Was retrieval or generation at fault?', 'Inspect the retrieved passages. If the correct passage is missing, measure retrieval recall. If it was present, examine grounding and citation selection.'],
 ['The first API call takes four seconds but later calls take 200 ms. What will you report?', 'Separate cold and warm latency, time to first token, and completion time. Include sample counts, output lengths and high percentiles.'],
 ['The user switches chats during streaming. How do you avoid showing stale text?', 'Cancel the old request and bind each incoming event to its conversation and request ID. Test delayed chunks, retries and backgrounding.'],
 ['A cheaper model is faster but less accurate. How would you decide?', 'Set quality and latency limits first. Compare cost per successful answer on the same cases and define a rollback condition.'],
 ['How would you test your own softmax implementation?', 'Check the sum, non-negativity, equal scores and invariance to a constant shift. Subtract the largest score to avoid overflow, then compare with PyTorch.'],
 ['A support assistant needs new product facts every day. What would you build first?', 'Start with retrieval over versioned documents, citations and a freshness test. Measure failures before deciding whether behavior needs fine-tuning.'],
 ['Can someone reproduce your best result from a clean checkout?', 'Give them one command, the dataset version, environment, seed, expected metric range and compute cost. Verify on a clean setup.'],
 ['How does your mobile background make you a stronger AI engineer?', 'Pick one real incident. Explain the user impact, the tradeoff you owned, how you measured quality or latency, and what changed after the fix.']
];

function recallCard(id) {
  const [prompt, answer] = recall[id-1];
  const key = 'recall-'+id;
  return `<div class="recall"><div class="eyebrow">Explain it from memory</div>
    <h3>${prompt}</h3><textarea rows="2" aria-label="Week ${id} answer" data-note="${key}" placeholder="Write your answer before looking…">${esc(state.notes[key])}</textarea>
    <details><summary>Compare your answer</summary><p>${answer}</p></details></div>`;
}
