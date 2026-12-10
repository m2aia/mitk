/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#include <QmitkTPointTool3DGUI.h>
#include <mitkMultiLabelEvents.h>
#include <mitkTPointTool3D.h>

#include <QMessageBox>
#include <QSignalBlocker>

#include <ui_QmitkTPointToolWidgetControls.h>

MITK_TOOL_GUI_MACRO(MITKSEGMENTATIONUI_EXPORT, QmitkTPointTool3DGUI, "")

QmitkTPointTool3DGUI::QmitkTPointTool3DGUI()
  : QmitkMultiLabelSegWithPreviewToolGUIBase(),
    m_Controls(std::make_unique<Ui::QmitkTPointToolWidgetControls>()),
    m_SuperclassEnableConfirmSegBtnFnc(m_EnableConfirmSegBtnFnc)
{
  // Confirming makes no sense before a preview exists.
  m_EnableConfirmSegBtnFnc = [this](bool enabled)
  {
    return !this->m_FirstPreviewComputation && this->m_SuperclassEnableConfirmSegBtnFnc(enabled);
  };
}

QmitkTPointTool3DGUI::~QmitkTPointTool3DGUI() = default;

void QmitkTPointTool3DGUI::ConnectNewTool(mitk::SegWithPreviewTool* newTool)
{
  Superclass::ConnectNewTool(newTool);

  newTool->IsTimePointChangeAwareOff();
  m_FirstPreviewComputation = true;
  m_Controls->resultLabel->clear();

  m_LabelObserver.Reset();
  if (auto segmentation = newTool->GetTargetSegmentation(); nullptr != segmentation)
  {
    m_LabelObserver.Reset(segmentation, mitk::AnyLabelEvent(), [this](const itk::EventObject&) { this->UpdateRegionList(); });
  }
  this->UpdateRegionList();
}

void QmitkTPointTool3DGUI::InitializeUI(QBoxLayout* mainLayout)
{
  auto wrapperWidget = new QWidget(this);
  mainLayout->addWidget(wrapperWidget);
  m_Controls->setupUi(wrapperWidget);

  connect(m_Controls->previewButton, &QPushButton::clicked, this, &QmitkTPointTool3DGUI::OnPreviewBtnClicked);

  Superclass::InitializeUI(mainLayout);
}

void QmitkTPointTool3DGUI::UpdateRegionList()
{
  auto tool = this->GetConnectedToolAs<mitk::TPointTool3D>();
  const auto segmentation = nullptr != tool ? tool->GetTargetSegmentation() : nullptr;

  auto comboBox = m_Controls->regionComboBox;
  const auto previousSelection = comboBox->currentData();

  const QSignalBlocker blocker(comboBox);
  comboBox->clear();
  comboBox->addItem("Whole image");

  if (nullptr != segmentation)
  {
    for (const auto& label : segmentation->GetLabels())
    {
      comboBox->addItem(QString("%1 [%2]").arg(QString::fromStdString(label->GetName())).arg(label->GetValue()), label->GetValue());
    }
  }

  const auto index = previousSelection.isValid() ? comboBox->findData(previousSelection) : -1;
  comboBox->setCurrentIndex(std::max(0, index));
}

void QmitkTPointTool3DGUI::UpdateResultLabel()
{
  auto tool = this->GetConnectedToolAs<mitk::TPointTool3D>();
  const auto filter = nullptr != tool ? tool->GetLastFilter() : nullptr;
  if (nullptr == filter)
  {
    m_Controls->resultLabel->clear();
    return;
  }

  if (!filter->GetThresholdFound())
  {
    m_Controls->resultLabel->setText("No threshold found (the histogram tail is fitted best by a single line). The mask is empty.");
    return;
  }

  const auto regionPixels = filter->GetNumberOfRegionPixels();
  const auto maskPixels = filter->GetNumberOfMaskPixels();
  const double percentage = regionPixels > 0 ? 100.0 * maskPixels / regionPixels : 0.0;
  m_Controls->resultLabel->setText(QString("Threshold: %1\nMask: %2 of %3 pixels (%4 %)")
    .arg(filter->GetThreshold(), 0, 'g', 6)
    .arg(maskPixels)
    .arg(regionPixels)
    .arg(percentage, 0, 'f', 2));
}

void QmitkTPointTool3DGUI::OnPreviewBtnClicked()
{
  auto tool = this->GetConnectedToolAs<mitk::TPointTool3D>();
  if (nullptr == tool)
    return;

  const auto regionData = m_Controls->regionComboBox->currentData();
  tool->SetRegionLabel(regionData.isValid()
    ? std::optional<mitk::MultiLabelSegmentation::LabelValueType>(regionData.value<mitk::MultiLabelSegmentation::LabelValueType>())
    : std::nullopt);
  tool->SetNumberOfBins(static_cast<unsigned int>(m_Controls->binsSpinBox->value()));
  tool->SetFitErrorMeasure(m_Controls->leastSquaresCheckBox->isChecked()
    ? mitk::TPointTool3D::FitError::LeastSquares
    : mitk::TPointTool3D::FitError::PlaquePicker);
  tool->SetDilationRadius(static_cast<unsigned int>(m_Controls->dilationSpinBox->value()));
  tool->SetCreateBackground(m_Controls->backgroundCheckBox->isChecked());

  m_FirstPreviewComputation = false;

  try
  {
    tool->UpdatePreview();
  }
  catch (const std::exception& e)
  {
    this->setCursor(Qt::ArrowCursor);
    m_FirstPreviewComputation = true;
    m_Controls->resultLabel->clear();
    QMessageBox::critical(nullptr, "T-Point", e.what());
    return;
  }

  // Filter errors are reported by the tool's error message and do not reach the catch above.
  if (nullptr == tool->GetLastFilter())
  {
    m_FirstPreviewComputation = true;
    m_Controls->resultLabel->clear();
    this->EnableWidgets(true);
    return;
  }

  this->UpdateResultLabel();
  this->SetLabelSetPreview(tool->GetPreviewSegmentation());
  tool->IsTimePointChangeAwareOn();
  this->ActualizePreviewLabelVisibility();
}

void QmitkTPointTool3DGUI::EnableWidgets(bool enabled)
{
  Superclass::EnableWidgets(enabled);
  m_Controls->settingsWidget->setEnabled(enabled);
  m_Controls->previewButton->setEnabled(enabled);
}
