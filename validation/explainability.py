"""Optional reusable Dropout score explanation; no Streamlit dependency."""
import numpy as np
import shap

def explain_dropout(model, X_train, one_row, top_k=5):
    """X_train must be the original training split in fitted feature order.
    one_row must contain exactly the ordered fitted input columns. Returns
    score contributions, not probability changes. No model fitting occurs.
    """
    features=list(model.feature_names_in_)
    if list(X_train.columns)!=features or list(one_row.columns)!=features or len(one_row)!=1 or len(X_train)<100:
        raise ValueError('Use original training data and one row in exact fitted feature order')
    prep=model.named_steps['preprocessor']; clf=model.named_steps['classifier']; index=list(clf.classes_).index('Dropout')
    def dense(a): return a.toarray() if hasattr(a,'toarray') else np.asarray(a)
    bg=dense(prep.transform(X_train.iloc[:100])); x=dense(prep.transform(one_row))
    ex=shap.LinearExplainer(clf,bg)(x); v=ex.values[0,:,index]; base=float(ex.base_values[0,index]); score=float(clf.decision_function(x)[0,index]); reconstructed=base+float(v.sum())
    np.testing.assert_allclose(reconstructed,score,rtol=1e-7,atol=1e-7)
    names=prep.get_feature_names_out(); pairs=[{'feature':str(n),'contribution':float(a)} for n,a in zip(names,v)]
    return {'explained_class':'Dropout','output_scale':'linear decision score','base_value':base,'decision_score':score,'reconstructed_score':reconstructed,
            'positive':sorted([p for p in pairs if p['contribution']>0],key=lambda p:-p['contribution'])[:top_k],
            'negative':sorted([p for p in pairs if p['contribution']<0],key=lambda p:p['contribution'])[:top_k]}
