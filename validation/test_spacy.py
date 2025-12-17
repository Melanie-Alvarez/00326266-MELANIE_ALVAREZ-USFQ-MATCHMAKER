from text_preprocessing import preprocess_text, NLP_EN, NLP_ES

print("NLP_EN:", NLP_EN)
print("NLP_ES:", NLP_ES)

print(preprocess_text("Our method outperformed others, attaining better results.", lang="en"))
