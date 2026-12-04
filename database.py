import os
import hashlib
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Boolean,
    DateTime, ForeignKey, Text
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///credit_platform.db")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


class Country(Base):
    __tablename__ = "countries"
    country_id = Column(Integer, primary_key=True, autoincrement=True)
    country_code = Column(Integer)
    country_alpha2 = Column(String(2))
    country_alpha3 = Column(String(3))
    country_name = Column(String(100), nullable=False)
    institutions = relationship("Institution", back_populates="country")


class Institution(Base):
    __tablename__ = "institutions"
    institution_id = Column(Integer, primary_key=True, autoincrement=True)
    institution_name = Column(String(300), nullable=False)
    country_id = Column(Integer, ForeignKey("countries.country_id", onupdate="CASCADE", ondelete="CASCADE"), nullable=False)
    institution_address = Column(String(200))
    institution_website = Column(String(200))
    institution_email = Column(String(300))
    institution_phone = Column(String(200))

    country = relationship("Country", back_populates="institutions")
    users = relationship("User", back_populates="institution")
    offres_credit = relationship("DemandeFinancement", back_populates="institution")


class User(Base):
    __tablename__ = "users"
    user_id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(100), unique=True, nullable=False)
    full_name = Column(String(150), nullable=False)
    email = Column(String(150), unique=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    # Rôles : 'admin', 'creancier', 'demandeur'
    role = Column(String(50), nullable=False)
    is_active = Column(Boolean, default=True)
    institution_id = Column(Integer, ForeignKey("institutions.institution_id"), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    institution = relationship("Institution", back_populates="users")
    demandes = relationship("DemandeFinancement", back_populates="demandeur", foreign_keys="DemandeFinancement.demandeur_id")


class DemandeFinancement(Base):
    __tablename__ = "demandes_financement"
    demande_id = Column(Integer, primary_key=True, autoincrement=True)
    demandeur_id = Column(Integer, ForeignKey("users.user_id"), nullable=False)
    institution_id = Column(Integer, ForeignKey("institutions.institution_id"), nullable=True)

    # Variables du modèle TP 05
    montant_demande = Column(Float, nullable=False)
    duree_mois = Column(Integer, nullable=False)
    revenu = Column(Float, nullable=False)
    mensualite_dette = Column(Float, nullable=False)
    ratio = Column(Float, nullable=False)
    anciennete = Column(Float, nullable=False)
    incidents = Column(Integer, nullable=False)

    # Résultats Scoring & Décision
    probabilite_defaut = Column(Float, nullable=False)
    seuil_applique = Column(Float, nullable=False)
    recommandation_ia = Column(String(50), nullable=False)  # 'Accorder' ou 'Refuser'
    statut = Column(String(50), default="En attente")       # 'En attente', 'Approuvée', 'Rejetée'
    commentaire_creancier = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    demandeur = relationship("User", back_populates="demandes", foreign_keys=[demandeur_id])
    institution = relationship("Institution", back_populates="offres_credit")


def init_db():
    Base.metadata.create_all(bind=engine)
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

            # Comptes de démonstration par défaut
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
    finally:
        db.close()
