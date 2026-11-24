import QtQuick
import QtQuick.Window
import "."

// Unified title-bar/toolbar area of a page: draggable, double-click to zoom, actions on the right.
Item {
    id: h
    property string title
    property string subtitle
    default property alias actions: actionsRow.data
    height: 60

    MouseArea {
        anchors.fill: parent
        onPressed: Window.window.beginMove()
        onDoubleClicked: Window.window.toggleMax()
    }
    Column {
        anchors.left: parent.left
        anchors.leftMargin: 22
        anchors.verticalCenter: parent.verticalCenter
        width: Math.max(0, actionsRow.x - 22 - 16)
        spacing: 1
        Text {
            width: parent.width
            elide: Text.ElideRight
            text: h.title
            font.family: Theme.font
            font.pixelSize: 18
            font.weight: Font.Bold
            color: Theme.text
        }
        Text {
            width: parent.width
            elide: Text.ElideMiddle
            text: h.subtitle
            visible: text !== ""
            font.family: Theme.font
            font.pixelSize: 12
            color: Theme.secondary
        }
    }
    Row {
        id: actionsRow
        anchors.right: parent.right
        anchors.rightMargin: 18
        anchors.verticalCenter: parent.verticalCenter
        spacing: 8
    }
}
