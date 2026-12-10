/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#include <mitkTPointTool3D.h>
#include <mitkLabelSetImageConverter.h>
#include <mitkLabelSetImageHelper.h>

#include <usGetModuleContext.h>
#include <usModule.h>
#include <usModuleContext.h>
#include <usModuleResource.h>

namespace mitk
{
  MITK_TOOL_MACRO(MITKSEGMENTATION_EXPORT, TPointTool3D, "T-Point Segmentation");
}

mitk::TPointTool3D::TPointTool3D()
  : SegWithPreviewTool()
{
  this->ResetsToEmptyPreviewOn();
  this->UseSpecialPreviewColorOff();
}

void mitk::TPointTool3D::Activated()
{
  Superclass::Activated();

  m_LastFilter = nullptr;
  this->SetLabelTransferScope(LabelTransferScope::AllLabels);
  this->SetLabelTransferMode(LabelTransferMode::AddLabel);
}

us::ModuleResource mitk::TPointTool3D::GetIconResource() const
{
  us::Module *module = us::GetModuleContext()->GetModule();
  return module->GetResource("TPoint.svg");
}

const char* mitk::TPointTool3D::GetName() const
{
  return "T-Point";
}

void mitk::TPointTool3D::SetRegionLabel(std::optional<MultiLabelSegmentation::LabelValueType> label)
{
  if (m_RegionLabel != label)
  {
    m_RegionLabel = label;
    this->Modified();
  }
}

std::optional<mitk::MultiLabelSegmentation::LabelValueType> mitk::TPointTool3D::GetRegionLabel() const
{
  return m_RegionLabel;
}

const mitk::TPointSegmentationFilter* mitk::TPointTool3D::GetLastFilter() const
{
  return m_LastFilter;
}

void mitk::TPointTool3D::DoUpdatePreview(const Image* inputAtTimeStep, const Image* /*oldSegAtTimeStep*/, MultiLabelSegmentation* previewImage, TimeStepType timeStep)
{
  // Built here rather than in UpdatePrepare(), whose exceptions bypass the preview error handling.
  if (m_RegionLabel.has_value() && m_RegionMask.IsNull())
  {
    const auto segmentation = this->GetTargetSegmentation();
    if (!segmentation->ExistLabel(*m_RegionLabel))
      mitkThrow() << "The region label " << *m_RegionLabel << " no longer exists in the segmentation.";
    m_RegionMask = CreateLabelMask(segmentation, *m_RegionLabel);
  }

  auto filter = TPointSegmentationFilter::New();
  filter->SetNumberOfBins(m_NumberOfBins);
  filter->SetFitErrorMeasure(m_FitErrorMeasure);
  filter->SetDilationRadius(m_DilationRadius);
  filter->SetCreateBackground(m_CreateBackground);
  if (m_RegionMask.IsNotNull())
    filter->SetRegionMask(GetImageByTimePoint(m_RegionMask, previewImage->GetTimeGeometry()->TimeStepToTimePoint(timeStep)));
  filter->SetInput(inputAtTimeStep);
  filter->Update();

  m_LastFilter = filter;
  previewImage->UpdateGroupImage(previewImage->GetActiveLayer(), filter->GetOutput(), timeStep);
}

void mitk::TPointTool3D::UpdatePrepare()
{
  Superclass::UpdatePrepare();

  m_RegionMask = nullptr;
  m_LastFilter = nullptr;

  auto preview = this->GetPreviewSegmentation();
  preview->RemoveLabels(preview->GetAllLabelValues());

  std::vector<std::string> names = { "T-Point mask" };
  if (m_CreateBackground)
    names.push_back("T-Point background");

  for (Label::PixelType value = 1; value <= names.size(); ++value)
  {
    auto label = LabelSetImageHelper::CreateNewLabel(preview, names[value - 1], true);
    label->SetValue(value);
    preview->AddLabel(label, preview->GetActiveLayer(), false, false);
  }
}
