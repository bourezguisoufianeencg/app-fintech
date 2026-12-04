import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from database import (
    init_db, SessionLocal, User, Institution, Country,
    DemandeFinancement, hash_password
)
from ml_engine import (
    train_credit_scoring_model, evaluer_seuil,
    run_flux_forecast, bond_duration
)

# Configuration de la page
st.set_page_config(
    page_title="FinScore Pro — Credit Scoring & Gestion Financement",
    page_icon="🏦",
    layout="wide"
)

# Initialisation BDD et Modèle IA en cache
from sqlalchemy.exc import OperationalError

def init_db():
    try:
        Base.metadata.create_all(bind=engine, checkfirst=True)
    except OperationalError:
        pass

    db = SessionLocal()
    try:
        if db.query(Country).count() == 0:
            maroc = Country(country_code=504, country_alpha2="MA", country_alpha3="MAR", country_name="Maroc")
            france = Country(country_code=250, country_alpha2="FR", country_alpha3="FRA", country_name="France")
            db.add_all([maroc, france])
            db.commit()

            inst1 = Institution(
                institution_name="Banque Atlas Financement",
                country_id=maroc.country_id,
                institution_address="Avenue Mohammed V, Rabat",
                institution_website="https://atlas-finance.ma",
                institution_email="credit@atlas-finance.ma",
                institution_phone="+212 5 37 00 00 00"
            )
            inst2 = Institution(
                institution_name="Crédit Horizon Europe",
                country_id=france.country_id,
                institution_address="12 Rue de la Paix, Paris",
                institution_website="https://horizon-credit.fr",
                institution_email="contact@horizon-credit.fr",
                institution_phone="+33 1 40 00 00 00"
            )
            db.add_all([inst1, inst2])
            db.commit()

            users = [
                User(
                    username="admin",
                    full_name="Administrateur Système",
                    email="admin@scoring.app",
                    password_hash=hash_password("admin123"),
                    role="admin",
                    is_active=True
                ),
                User(
                    username="creancier",
                    full_name="Analyste Crédit (Atlas)",
                    email="analyste@atlas-finance.ma",
                    password_hash=hash_password("creancier123"),
                    role="creancier",
                    institution_id=inst1.institution_id,
                    is_active=True
                ),
                User(
                    username="demandeur",
                    full_name="Karim Benali",
                    email="karim.benali@email.com",
                    password_hash=hash_password("demandeur123"),
                    role="demandeur",
                    is_active=True
                ),
            ]
            db.add_all(users)
            db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


def login_page():
    st.title("🏦 FinScore Pro — Plateforme de Credit Scoring")
    st.markdown("Système intégré d'évaluation du risque de défaut, prévision de flux et gestion multi-acteurs.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("🔐 Connexion")
        with st.form("login_form"):
            username = st.text_input("Nom d'utilisateur")
            password = st.text_input("Mot de passe", type="password")
            submitted = st.form_submit_button("Se connecter", use_container_width=True)

            if submitted:
                db = SessionLocal()
                user = db.query(User).filter(
                    User.username == username,
                    User.password_hash == hash_password(password)
                ).first()
                if user:
                    if not user.is_active:
                        st.error("Ce compte a été désactivé par l'administrateur.")
                    else:
                        st.session_state["user"] = {
                            "user_id": user.user_id,
                            "username": user.username,
                            "full_name": user.full_name,
                            "role": user.role,
                            "institution_id": user.institution_id
                        }
                        st.rerun()
                else:
                    st.error("Identifiants incorrects.")
                db.close()

        st.info(
            "**Comptes de démonstration :**\n"
            "- **Administrateur** : `admin` / `admin123`\n"
            "- **Créancier** : `creancier` / `creancier123`\n"
            "- **Demandeur** : `demandeur` / `demandeur123`"
        )

    with col2:
        st.subheader("📝 Créer un compte (Inscription)")
        with st.form("register_form"):
            new_full_name = st.text_input("Nom complet / Raison sociale")
            new_username = st.text_input("Identifiant unique")
            new_email = st.text_input("Adresse email")
            new_password = st.text_input("Mot de passe", type="password")
            new_role = st.selectbox("Profil", ["demandeur", "creancier"], format_func=lambda x: "Demandeur de financement" if x == "demandeur" else "Créancier / Institution financière")

            db = SessionLocal()
            institutions = db.query(Institution).all()
            inst_map = {i.institution_name: i.institution_id for i in institutions}
            db.close()

            selected_inst = None
            if new_role == "creancier" and inst_map:
                selected_inst_name = st.selectbox("Institution de rattachement", list(inst_map.keys()))
                selected_inst = inst_map[selected_inst_name]

            reg_submit = st.form_submit_button("Créer mon compte", use_container_width=True)
            if reg_submit:
                if not (new_full_name and new_username and new_email and new_password):
                    st.warning("Veuillez remplir tous les champs obligatoires.")
                else:
                    db = SessionLocal()
                    exists = db.query(User).filter((User.username == new_username) | (User.email == new_email)).first()
                    if exists:
                        st.error("Ce nom d'utilisateur ou cet email est déjà utilisé.")
                    else:
                        u = User(
                            username=new_username,
                            full_name=new_full_name,
                            email=new_email,
                            password_hash=hash_password(new_password),
                            role=new_role,
                            institution_id=selected_inst if new_role == "creancier" else None
                        )
                        db.add(u)
                        db.commit()
                        st.success("Compte créé avec succès ! Vous pouvez vous connecter.")
                    db.close()


# ==============================================================================
# ESPACE DEMANDEUR DE FINANCEMENT
# ==============================================================================
def view_demandeur(user_info):
    st.header(f"💼 Espace Demandeur — {user_info['full_name']}")
    tab1, tab2, tab3 = st.tabs([
        "📄 Nouvelle Demande & Simulation Score",
        "📊 Mes Demandes de Financement",
        "🧮 Simulateur Financier & Duration"
    ])

    bundle = st.session_state["scoring_bundle"]
    model = bundle["model"]
    seuil_opt = bundle["seuil_optimal"]

    db = SessionLocal()
    institutions = db.query(Institution).all()
    inst_options = {f"{i.institution_name} ({i.country.country_name})": i.institution_id for i in institutions}

    with tab1:
        st.subheader("Soumettre un dossier de financement")
        col_form, col_res = st.columns([1, 1])

        with col_form:
            inst_label = st.selectbox("Institution créancière cible", list(inst_options.keys()))
            montant = st.number_input("Montant demandé (€)", min_value=500.0, max_value=500000.0, value=15000.0, step=500.0)
            duree = st.slider("Durée de remboursement (mois)", min_value=6, max_value=120, value=36)
            revenu = st.number_input("Revenu mensuel net (€)", min_value=500.0, max_value=50000.0, value=3200.0, step=100.0)
            charges_existantes = st.number_input("Charges de dettes mensuelles existantes (€)", min_value=0.0, max_value=20000.0, value=450.0, step=50.0)
            anciennete = st.number_input("Ancienneté professionnelle (années)", min_value=0.0, max_value=45.0, value=6.0, step=0.5)
            incidents = st.number_input("Nombre d'incidents de paiement (12 derniers mois)", min_value=0, max_value=15, value=0)

            # Calcul automatique de la nouvelle mensualité estimée et du ratio d'endettement
            mensualite_estimee = montant / duree
            mensualite_totale = charges_existantes + mensualite_estimee
            ratio = mensualite_totale / revenu

            st.info(f"**Mensualité totale estimée :** {mensualite_totale:.2f} € | **Ratio dette/revenu :** {ratio:.2%}")

            if st.button("Évaluer et Soumettre la demande", type="primary", use_container_width=True):
                X_input = pd.DataFrame([{
                    "revenu": revenu,
                    "ratio": ratio,
                    "anciennete": anciennete,
                    "incidents": incidents
                }])
                prob_defaut = float(model.predict_proba(X_input)[0, 1])
                recommandation = "Refuser" if prob_defaut >= seuil_opt else "Accorder"

                nouvelle_demande = DemandeFinancement(
                    demandeur_id=user_info["user_id"],
                    institution_id=inst_options[inst_label],
                    montant_demande=montant,
                    duree_mois=duree,
                    revenu=revenu,
                    mensualite_dette=mensualite_totale,
                    ratio=ratio,
                    anciennete=anciennete,
                    incidents=incidents,
                    probabilite_defaut=prob_defaut,
                    seuil_applique=seuil_opt,
                    recommandation_ia=recommandation,
                    statut="En attente"
                )
                db.add(nouvelle_demande)
                db.commit()
                st.session_state["last_eval"] = (prob_defaut, seuil_opt, recommandation)
                st.success("Votre demande a été enregistrée et transmise au créancier !")

        with col_res:
            st.subheader("Diagnostic Instantané de Risque")
            if "last_eval" in st.session_state:
                prob, seuil, rec = st.session_state["last_eval"]
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%"},
                    title={"text": "Probabilité de Défaut à 12 mois"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#e74c3c" if rec == "Refuser" else "#2ecc71"},
                        "threshold": {
                            "line": {"color": "black", "width": 4},
                            "thickness": 0.75,
                            "value": seuil * 100
                        }
                    }
                ))
                st.plotly_chart(fig, use_container_width=True)
                if rec == "Accorder":
                    st.success(f"✅ Pré-accord favorable (Risque {prob:.2%} < Seuil critique {seuil:.0%})")
                else:
                    st.warning(f"⚠️ Revue approfondie requise (Risque {prob:.2%} ≥ Seuil critique {seuil:.0%})")
            else:
                st.write("Remplissez le formulaire à gauche pour calculer votre probabilité de défaut et soumettre votre dossier.")

    with tab2:
        st.subheader("Historique et statut de vos demandes")
        mes_demandes = db.query(DemandeFinancement).filter(
            DemandeFinancement.demandeur_id == user_info["user_id"]
        ).order_by(DemandeFinancement.created_at.desc()).all()

        if mes_demandes:
            rows = []
            for d in mes_demandes:
                rows.append({
                    "ID": d.demande_id,
                    "Date": d.created_at.strftime("%Y-%m-%d %H:%M"),
                    "Créancier": d.institution.institution_name if d.institution else "-",
                    "Montant (€)": d.montant_demande,
                    "Durée (mois)": d.duree_mois,
                    "Ratio": f"{d.ratio:.1%}",
                    "Score Défaut": f"{d.probabilite_defaut:.2%}",
                    "Avis IA": d.recommandation_ia,
                    "Statut Final": d.statut,
                    "Note Analyste": d.commentaire_creancier or ""
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("Vous n'avez soumis aucune demande de financement pour le moment.")

    with tab3:
        st.subheader("Calculateur de Duration & Valorisation (TP 01)")
        c1, c2 = st.columns(2)
        with c1:
            cf_str = st.text_input("Flux financiers (séparés par des virgules)", "123.76, 123.76, 123.76, 123.76, 1123.76")
            t_str = st.text_input("Échéances en années (séparées par des virgules)", "1, 2, 3, 4, 5")
            ytm = st.number_input("Taux de rendement annuel (YTM)", min_value=0.001, max_value=0.50, value=0.10, step=0.005, format="%.3f")
            freq = st.selectbox("Fréquence de paiement / an", [1, 2, 4, 12], index=0)
            if st.button("Calculer Duration"):
                try:
                    cfs = [float(x.strip()) for x in cf_str.split(",")]
                    ts = [float(x.strip()) for x in t_str.split(",")]
                    prix, d_mac, d_mod = bond_duration(cfs, ts, ytm, freq)
                    c2.metric("Valeur Actuelle (Prix)", f"{prix:.2f} €")
                    c2.metric("Duration de Macaulay", f"{d_mac:.4f} ans")
                    c2.metric("Duration Modifiée", f"{d_mod:.4f} ans")
                except Exception as e:
                    st.error(f"Erreur de saisie : {e}")

    db.close()


# ==============================================================================
# ESPACE CRÉANCIER / ANALYSTE RISQUE
# ==============================================================================
def view_creancier(user_info):
    st.header(f"🏛️ Espace Créancier — {user_info['full_name']}")
    db = SessionLocal()

    tab1, tab2, tab3 = st.tabs([
        "📋 Instruction des Dossiers",
        "🎛️ Calibration du Seuil & Coût Financier (TP 05)",
        "📈 Prévision des Flux Financiers (TP 04)"
    ])

    bundle = st.session_state["scoring_bundle"]

    with tab1:
        st.subheader("Dossiers de financement reçus")
        query = db.query(DemandeFinancement)
        if user_info.get("institution_id"):
            query = query.filter(DemandeFinancement.institution_id == user_info["institution_id"])
        dossiers = query.order_by(DemandeFinancement.created_at.desc()).all()

        if not dossiers:
            st.info("Aucun dossier en attente pour votre institution.")
        else:
            df_dossiers = pd.DataFrame([{
                "ID": d.demande_id,
                "Demandeur": d.demandeur.full_name,
                "Montant (€)": d.montant_demande,
                "Revenu (€)": d.revenu,
                "Ratio": round(d.ratio, 3),
                "Ancienneté": d.anciennete,
                "Incidents": d.incidents,
                "Prob. Défaut": round(d.probabilite_defaut, 4),
                "Avis IA": d.recommandation_ia,
                "Statut": d.statut
            } for d in dossiers])
            st.dataframe(df_dossiers, use_container_width=True)

            st.markdown("---")
            st.subheader("Prendre une décision sur un dossier")
            dossier_ids = [d.demande_id for d in dossiers]
            selected_id = st.selectbox("Sélectionner l'ID du dossier", dossier_ids)
            dossier_obj = db.query(DemandeFinancement).filter(DemandeFinancement.demande_id == selected_id).first()

            col_a, col_b = st.columns(2)
            with col_a:
                st.write(f"**Client :** {dossier_obj.demandeur.full_name} ({dossier_obj.demandeur.email})")
                st.write(f"**Probabilité de défaut estimée :** `{dossier_obj.probabilite_defaut:.2%}` (Seuil modèle : `{dossier_obj.seuil_applique:.0%}`)")
                st.write(f"**Recommandation algorithmique :** `{dossier_obj.recommandation_ia}`")
            with col_b:
                nouveau_statut = st.selectbox("Décision finale", ["Approuvée", "Rejetée", "En attente"])
                commentaire = st.text_area("Commentaire / Justification de l'analyste", value=dossier_obj.commentaire_creancier or "")
                if st.button("Enregistrer la décision", type="primary"):
                    dossier_obj.statut = nouveau_statut
                    dossier_obj.commentaire_creancier = commentaire
                    db.commit()
                    st.success(f"Dossier #{selected_id} mis à jour : {nouveau_statut}")
                    st.rerun()

    with tab2:
        st.subheader("Optimisation du seuil de décision selon la matrice de coûts")
        col_param, col_chart = st.columns([1, 2])
        with col_param:
            cout_fp = st.number_input("Coût d'une fausse alerte (FP) en $", min_value=1, max_value=500, value=20)
            cout_fn = st.number_input("Coût d'un défaut manqué (FN) en $", min_value=100, max_value=10000, value=1000)
            seuil_manuel = st.slider("Tester un seuil de décision", 0.05, 0.50, float(bundle["seuil_optimal"]), 0.05)

            if st.button("Recalculer le modèle sur validation interne"):
                st.session_state["scoring_bundle"] = train_credit_scoring_model(cout_fp=cout_fp, cout_fn=cout_fn)
                bundle = st.session_state["scoring_bundle"]
                st.success(f"Nouveau seuil optimal : {bundle['seuil_optimal']:.2f}")

            st.metric("AUC-ROC (Jeu de Test)", bundle["auc"])
            st.metric("Seuil Optimal (Validation)", f"{bundle['seuil_optimal']:.2f}")

        with col_chart:
            grille = bundle["grille_validation"]
            fig = px.line(
                grille, x="seuil", y="cout_$", markers=True,
                title="Coût financier ($) selon le seuil de classification (Validation interne)",
                labels={"seuil": "Seuil de probabilité de défaut", "cout_$": "Coût financier ($)"}
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(grille, use_container_width=True)

    with tab3:
        st.subheader("Prévision des flux de trésorerie par Régression Ridge (TP 04)")
        uploaded_flux = st.file_uploader("Importer un fichier flux.xlsx (optionnel — données simulées par défaut)", type=["xlsx", "csv"])
        df_custom = None
        if uploaded_flux is not None:
            if uploaded_flux.name.endswith(".csv"):
                df_custom = pd.read_csv(uploaded_flux, index_col=0, parse_dates=True)
            else:
                df_custom = pd.read_excel(uploaded_flux, index_col=0, parse_dates=True)

        res_df, metrics = run_flux_forecast(df_custom)
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE Modèle Ridge", metrics["Ridge"]["MAE"], delta=round(metrics["Ridge"]["MAE"] - metrics["Naif"]["MAE"], 3), delta_color="inverse")
        m2.metric("RMSE Modèle Ridge", metrics["Ridge"]["RMSE"], delta=round(metrics["Ridge"]["RMSE"] - metrics["Naif"]["RMSE"], 3), delta_color="inverse")
        m3.metric("Alpha Optimal (TimeSeriesSplit)", metrics["best_alpha"])

        fig_flux = px.line(
            res_df, x="Date", y=["Flux_Reel", "Prediction_Ridge", "Prediction_Naive"],
            title="Comparaison Flux Réels vs Prédiction Ridge & Modèle Naïf"
        )
        st.plotly_chart(fig_flux, use_container_width=True)

    db.close()


# ==============================================================================
# ESPACE ADMINISTRATEUR
# ==============================================================================
def view_admin(user_info):
    st.header(f"🛡️ Administration Système — {user_info['full_name']}")
    db = SessionLocal()

    tab1, tab2, tab3 = st.tabs([
        "👥 Gestion des Utilisateurs",
        "🏦 Institutions & Pays (models.py)",
        "📊 Supervision Globale & Base de Données"
    ])

    with tab1:
        st.subheader("Liste des utilisateurs enregistrés")
        users = db.query(User).all()
        user_rows = [{
            "ID": u.user_id,
            "Identifiant": u.username,
            "Nom Complet": u.full_name,
            "Email": u.email,
            "Rôle": u.role,
            "Institution": u.institution.institution_name if u.institution else "Aucune",
            "Actif": u.is_active
        } for u in users]
        st.dataframe(pd.DataFrame(user_rows), use_container_width=True)

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Modifier le rôle ou le statut d'un utilisateur")
            target_user_id = st.selectbox("Utilisateur (ID)", [u.user_id for u in users], format_func=lambda uid: next(f"{u.username} ({u.role})" for u in users if u.user_id == uid))
            target_user = db.query(User).filter(User.user_id == target_user_id).first()

            new_role = st.selectbox("Nouveau rôle", ["demandeur", "creancier", "admin"], index=["demandeur", "creancier", "admin"].index(target_user.role))
            active_flag = st.checkbox("Compte actif", value=target_user.is_active)

            insts = db.query(Institution).all()
            inst_dict = {"Aucune": None}
            inst_dict.update({i.institution_name: i.institution_id for i in insts})
            sel_inst = st.selectbox("Institution associée (pour créancier)", list(inst_dict.keys()))

            if st.button("Appliquer les modifications", type="primary"):
                target_user.role = new_role
                target_user.is_active = active_flag
                target_user.institution_id = inst_dict[sel_inst]
                db.commit()
                st.success("Utilisateur mis à jour.")
                st.rerun()

        with c2:
            st.subheader("Ajouter un utilisateur")
            with st.form("admin_add_user"):
                u_name = st.text_input("Identifiant")
                f_name = st.text_input("Nom complet")
                u_mail = st.text_input("Email")
                u_pass = st.text_input("Mot de passe", type="password")
                u_role = st.selectbox("Rôle", ["demandeur", "creancier", "admin"])
                if st.form_submit_button("Créer l'utilisateur"):
                    if u_name and f_name and u_mail and u_pass:
                        db.add(User(
                            username=u_name, full_name=f_name, email=u_mail,
                            password_hash=hash_password(u_pass), role=u_role
                        ))
                        db.commit()
                        st.success("Utilisateur ajouté.")
                        st.rerun()

    with tab2:
        st.subheader("Référentiel des Pays et Institutions Financières")
        col_c, col_i = st.columns(2)

        with col_c:
            st.markdown("**Ajouter un Pays**")
            with st.form("add_country"):
                c_name = st.text_input("Nom du pays (ex: Maroc)")
                c_a2 = st.text_input("Code Alpha-2 (ex: MA)", max_chars=2)
                c_a3 = st.text_input("Code Alpha-3 (ex: MAR)", max_chars=3)
                c_code = st.number_input("Code ISO numérique", value=504, step=1)
                if st.form_submit_button("Ajouter Pays"):
                    if c_name:
                        db.add(Country(country_name=c_name, country_alpha2=c_a2.upper(), country_alpha3=c_a3.upper(), country_code=c_code))
                        db.commit()
                        st.success("Pays ajouté.")
                        st.rerun()

            countries = db.query(Country).all()
            st.dataframe(pd.DataFrame([{
                "ID": c.country_id, "Pays": c.country_name, "Alpha2": c.country_alpha2, "Code": c.country_code
            } for c in countries]), use_container_width=True)

        with col_i:
            st.markdown("**Ajouter une Institution Créancière**")
            countries = db.query(Country).all()
            c_map = {c.country_name: c.country_id for c in countries}
            with st.form("add_inst"):
                i_name = st.text_input("Nom de l'institution")
                i_country = st.selectbox("Pays", list(c_map.keys()))
                i_addr = st.text_input("Adresse")
                i_mail = st.text_input("Email contact")
                i_phone = st.text_input("Téléphone")
                i_web = st.text_input("Site web")
                if st.form_submit_button("Ajouter Institution"):
                    if i_name and c_map:
                        db.add(Institution(
                            institution_name=i_name, country_id=c_map[i_country],
                            institution_address=i_addr, institution_email=i_mail,
                            institution_phone=i_phone, institution_website=i_web
                        ))
                        db.commit()
                        st.success("Institution ajoutée.")
                        st.rerun()

            insts = db.query(Institution).all()
            st.dataframe(pd.DataFrame([{
                "ID": i.institution_id, "Institution": i.institution_name,
                "Pays": i.country.country_name if i.country else "-",
                "Email": i.institution_email
            } for i in insts]), use_container_width=True)

    with tab3:
        st.subheader("Supervision du portefeuille global & Entraînement personnalisé")
        all_demandes = db.query(DemandeFinancement).all()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Utilisateurs totaux", db.query(User).count())
        k2.metric("Institutions actives", db.query(Institution).count())
        k3.metric("Dossiers soumis", len(all_demandes))
        montant_total = sum(d.montant_demande for d in all_demandes)
        k4.metric("Volume demandé (€)", f"{montant_total:,.0f} €")

        st.markdown("---")
        st.markdown("**Réentraîner le modèle de Credit Scoring avec vos propres données (`credit_score_1.xlsx`)**")
        uploaded_credit = st.file_uploader("Charger un fichier Excel/CSV contenant les colonnes : revenu, ratio, anciennete, incidents, defaut", type=["xlsx", "csv"])
        if uploaded_credit is not None:
            df_new = pd.read_csv(uploaded_credit) if uploaded_credit.name.endswith(".csv") else pd.read_excel(uploaded_credit)
            required_cols = {"revenu", "ratio", "anciennete", "incidents", "defaut"}
            if required_cols.issubset(set(df_new.columns)):
                st.session_state["scoring_bundle"] = train_credit_scoring_model(df=df_new)
                st.success(f"Modèle réentraîné sur {len(df_new)} dossiers ! Nouvelle AUC : {st.session_state['scoring_bundle']['auc']}")
            else:
                st.error(f"Colonnes manquantes. Colonnes requises : {required_cols}")

    db.close()


# ==============================================================================
# ROUTAGE PRINCIPAL
# ==============================================================================
if st.session_state["user"] is None:
    login_page()
else:
    u = st.session_state["user"]
    with st.sidebar:
        st.title("🏦 FinScore Pro")
        st.write(f"Connecté : **{u['full_name']}**")
        role_labels = {
            "admin": "🛡️ Administrateur",
            "creancier": "🏛️ Créancier",
            "demandeur": "💼 Demandeur"
        }
        st.caption(f"Profil : {role_labels.get(u['role'], u['role'])}")
        st.markdown("---")
        if st.button("Se déconnecter", use_container_width=True):
            st.session_state["user"] = None
            st.rerun()

    if u["role"] == "demandeur":
        view_demandeur(u)
    elif u["role"] == "creancier":
        view_creancier(u)
    elif u["role"] == "admin":
        view_admin(u)
