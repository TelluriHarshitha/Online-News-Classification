import shutil
from django.shortcuts import render
from sklearn.model_selection import train_test_split

from Online_news_article_Classifictaion.settings import MEDIA_ROOT, MEDIA_URL



from .models import userRegisteredTable
from django.core.exceptions import ValidationError
from django.contrib import messages


def userRegisterCheck(request):
    if request.method == "POST":
        name = request.POST.get("name")
        email = request.POST.get("email")
        username = request.POST.get("loginId")
        mobile = request.POST.get("mobile")
        password = request.POST.get("password")
        

        # Create an instance of the model
        user = userRegisteredTable(
            name=name,
            email=email,
            loginid=username,
            mobile=mobile,
            password=password,
            
        )

        try:
            # Validate using model field validators
            user.full_clean()
            
            # Save to DB
            user.save()
            messages.success(request,'registration Successfully done,please wait for admin APPROVAL')
            return render(request, "userRegisterForm.html")


        except ValidationError as ve:
            # Get a list of error messages to display
            error_messages = []
            for field, errors in ve.message_dict.items():
                for error in errors:
                    error_messages.append(f"{field.capitalize()}: {error}")
            return render(request, "userRegisterForm.html", {"messages": error_messages})

        except Exception as e:
            # Handle other exceptions (like unique constraint fails)
            return render(request, "userRegisterForm.html", {"messages": [str(e)]})

    return render(request, "userRegisterForm.html")


def userLoginCheck(request):
    if request.method=='POST':
        username=request.POST['username']
        password=request.POST['password']

        try:
            user=userRegisteredTable.objects.get(loginid=username,password=password)

            if user.status=='Active':
                request.session['id']=user.id
                request.session['name']=user.name
                request.session['email']=user.email
                
                return render(request,'users/userHome.html')
            else:
                messages.error(request,'Status not activated please wait for admin approval')
                return render(request,'userLoginForm.html')
        except:
            messages.error(request,'Invalid details please enter details carefully or Please Register')
            return render(request,'userLoginForm.html')
    return render(request,'userLoginForm.html')


def userHome(request):
    if not request.session.get('id'):
        return render(request,'userLoginForm.html')
    return render(request,'users/userHome.html')


import os
import re
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.feature_selection import SelectKBest, chi2
# =====================================================================
# TRAIN ALL MODELS
# =====================================================================

import pandas as pd
def training(request):
    if not request.session.get('id'):
        return render(request,'userLoginForm.html')

    #     # =========================================
    # # TEXT CLEANING
    # # =========================================
    # def clean_text(text):
    #     text = str(text).lower()
    #     text = re.sub(r'[^a-z\s]', '', text)
    #     text = re.sub(r'\s+', ' ', text).strip()
    #     return text


    # # =========================================
    # # LOAD DATA
    # # =========================================
    # df = pd.read_csv(r"media/artical_balanced_dataset.csv")
    # df = df.dropna(subset=['title', 'category'])
    # df['title'] = df['title'].apply(clean_text)


    # # =========================================
    # # TRAIN TEST SPLIT
    # # =========================================
    # X_train, X_test, y_train, y_test = train_test_split(
    #     df['title'],
    #     df['category'],
    #     test_size=0.2,
    #     stratify=df['category'],
    #     random_state=42
    # )


    # # =========================================
    # # FEATURE ENGINEERING
    # # =========================================
    # word_vectorizer = TfidfVectorizer(
    #     analyzer='word',
    #     ngram_range=(1,3),
    #     max_features=40000,
    #     stop_words='english',
    #     sublinear_tf=True,
    #     min_df=2
    # )

    # char_vectorizer = TfidfVectorizer(
    #     analyzer='char',
    #     ngram_range=(3,6),
    #     max_features=30000,
    #     sublinear_tf=True,
    #     min_df=2
    # )

    # combined_features = FeatureUnion([
    #     ('word_tfidf', word_vectorizer),
    #     ('char_tfidf', char_vectorizer)
    # ])


    # # =========================================
    # # PIPELINE
    # # =========================================
    # pipeline = Pipeline([
    #     ('features', combined_features),
    #     ('select', SelectKBest(chi2, k=50000)),
    #     ('clf', ComplementNB())
    # ])


    # # =========================================
    # # GRID SEARCH
    # # =========================================
    # param_grid = {
    #     'clf__alpha': [0.1, 0.3, 0.5, 1.0]
    # }

    # grid = GridSearchCV(
    #     pipeline,
    #     param_grid,
    #     cv=5,
    #     scoring='accuracy',
    #     n_jobs=-1,
    #     return_train_score=True
    # )

    # grid.fit(X_train, y_train)

    # best_model = grid.best_estimator_


    # # =========================================
    # # TEST EVALUATION
    # # =========================================
    # y_pred = best_model.predict(X_test)
    # accuracy = accuracy_score(y_test, y_pred)

    # report_dict = classification_report(
    #     y_test,
    #     y_pred,
    #     output_dict=True
    # )

    # report_df = pd.DataFrame(report_dict).transpose()

    # print("Final Accuracy:", accuracy)


    # # =========================================
    # # SAVE MODEL
    # # =========================================
    # joblib.dump(best_model, "media/complement_nb_model.pkl")


    # # =========================================
    # # SAVE CLASSIFICATION REPORT
    # # =========================================
    # report_df.to_csv("media/classification_report.csv")


    # # =========================================
    # # SAVE CONFUSION MATRIX
    # # =========================================
    # cm = confusion_matrix(y_test, y_pred)
    # cm_df = pd.DataFrame(
    #     cm,
    #     index=best_model.classes_,
    #     columns=best_model.classes_
    # )
    # cm_df.to_csv("media/confusion_matrix.csv")


    # # =========================================
    # # SAVE SUMMARY METRICS
    # # =========================================
    # summary_metrics = pd.DataFrame({
    #     "Accuracy": [accuracy],
    #     "Macro_Precision": [report_dict["macro avg"]["precision"]],
    #     "Macro_Recall": [report_dict["macro avg"]["recall"]],
    #     "Macro_F1": [report_dict["macro avg"]["f1-score"]],
    #     "Weighted_Precision": [report_dict["weighted avg"]["precision"]],
    #     "Weighted_Recall": [report_dict["weighted avg"]["recall"]],
    #     "Weighted_F1": [report_dict["weighted avg"]["f1-score"]],
    # })

    # summary_metrics.to_csv("media/summary__metrics.csv", index=False)

 


   

    # print("All metrics and model saved successfully.")


    results1=pd.read_csv(r'media\summary_metrics.csv')
    dff=results1.to_html()
    # Pass DataFrame to template (convert to dict for easier rendering)
    return render(request, 'users/training.html', {
         
        'results_df':dff  # Convert DataFrame to list of dictionaries
    })
import os
import re
import joblib
from django.shortcuts import render
from django.views.decorators.csrf import csrf_protect


# Same cleaning function used during training
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


@csrf_protect
def prediction(request):

    result = None
    confidence = None
    error = None

    try:
        MODEL_PATH = os.path.join("media", "complement_nb_model.pkl")

        # Load model only once
        global model
        if 'model' not in globals():
            model = joblib.load(MODEL_PATH)

        if request.method == "POST":

            user_text = request.POST.get("articleText")

            if user_text:

                # Clean text same as training
                processed_text = clean_text(user_text)
                print(f"Processed Text: {processed_text}")  # Debugging statement
                # Predict class
                predicted_class = model.predict([processed_text])[0]

                # Predict probabilities
                probs = model.predict_proba([processed_text])[0]
                confidence_score = max(probs)

                result = f"Predicted Category: {predicted_class}"
                confidence = f"{confidence_score * 100:.2f}%"
                print(f"Predicted Class: {predicted_class}, Confidence: {confidence}")  # Debugging statement

    except Exception as e:
        error = f"Error: {str(e)}"

    return render(request, "users/prediction.html", {
        "result": result,
        "confidence": confidence,
        "error": error
    })
