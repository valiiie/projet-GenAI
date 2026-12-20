// Google Apps Script : crée le questionnaire à partir de 25 PNG dans un dossier Drive.
// Ne déposer dans le dossier QUE image_01.png à image_25.png (pas private_key.csv).
const DOSSIER_ID = 'REMPLACER_PAR_ID_DOSSIER_DRIVE';

function creerFormulaireTestAveugle() {
  if (DOSSIER_ID === 'REMPLACER_PAR_ID_DOSSIER_DRIVE') {
    throw new Error('Remplacer DOSSIER_ID par l’identifiant du dossier Drive.');
  }

  const folder = DriveApp.getFolderById(DOSSIER_ID);
  const files = folder.getFiles();
  const byName = {};
  while (files.hasNext()) {
    const file = files.next();
    byName[file.getName()] = file;
  }

  const filenames = Array.from({length: 25}, (_, index) =>
    `image_${String(index + 1).padStart(2, '0')}.png`);
  const missing = filenames.filter(name => !byName[name]);
  if (missing.length) {
    throw new Error('Images manquantes dans Drive : ' + missing.join(', '));
  }

  const form = FormApp.create('Test à l’aveugle — visages cartoon');
  form.setDescription(
    'Pour chaque visage, choisissez s’il vient du jeu de données de référence ' +
    'ou s’il a été créé par l’un de nos modèles. Répondez selon votre impression, ' +
    'sans aide extérieure. Il y a 25 images ; les résultats seront analysés sous forme agrégée.');

  filenames.forEach((name, index) => {
    const number = String(index + 1).padStart(2, '0');
    form.addImageItem()
      .setTitle('Image ' + number)
      .setImage(byName[name].getBlob());
    form.addMultipleChoiceItem()
      .setTitle('Origine de l’image ' + number)
      .setChoiceValues([
        'Image du jeu de données',
        'Image générée par un modèle',
      ])
      .setRequired(true);
  });

  form.setPublished(true);
  console.log('Lien de réponse : ' + form.getPublishedUrl());
  console.log('Lien de modification : ' + form.getEditUrl());
}
